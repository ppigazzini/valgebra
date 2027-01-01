//! The oracle's own corpus: every question `LeafRelations` asks, driven here.
//!
//! This file exists for the mutation sweep. The answers in this module are
//! exercised all day by the decision suite in `tests/`, and that suite is
//! pytest, which `cargo mutants` cannot observe: a Rust row that only
//! constructs the pool and reads it back leaves most of the mutants of
//! `oracle.rs` alive.
//!
//! So the rows below hand the oracle two pool slots, or a class and a kind, and
//! read the `Option<bool>` it answers. That is deliberately *not* what the
//! pytest suite does: there a schema is compiled and `is_subtype_of` is asked,
//! and what the oracle returned is visible only through the decision the core
//! made from it. A row that did the same in Rust would prove the decision, not
//! the answer, and would leave the same mutants alive.
//!
//! Three answers everywhere, and the third is the point. `None` is "this oracle
//! cannot read that", which the core folds into a conservative verdict; `false`
//! is a refutation the core is entitled to act on. Confusing the two is the
//! unsound direction, so every row that expects `None` says so rather than
//! reading it as a negative.

use std::ffi::CString;

use pyo3::types::{PyDict, PyList};
use rusty_fork::rusty_fork_test;

use super::*;
use crate::validator::Validator;
use valgebra_core::descr::wide::WideInt;

/// A validator holding `literals` as its pool, for an oracle to read.
fn pooled(literals: Vec<Py<PyAny>>) -> Validator {
    Validator::new(Schema::ANYTHING, literals, Vec::new())
}

/// Evaluate `source` in a namespace with `types` and `enum` available.
fn built<'py>(py: Python<'py>, source: &str) -> Bound<'py, PyAny> {
    let namespace = PyDict::new(py);
    for module in ["types", "enum", "typing"] {
        namespace
            .set_item(module, py.import(module).expect("the module imports"))
            .expect("a namespace holds it");
    }
    py.eval(
        &CString::new(source).expect("no interior nul"),
        Some(&namespace),
        None,
    )
    .expect("the expression evaluates")
}

/// Run `read` against an oracle over `literals`.
fn asking<T>(
    py: Python<'_>,
    literals: Vec<Py<PyAny>>,
    read: impl FnOnce(&PoolRelations<'_, '_>) -> T,
) -> T {
    let held = pooled(literals);
    let oracle = PoolRelations::new(py, &held.literals, &held.definitions);
    read(&oracle)
}

#[test]
fn a_literal_is_a_subtype_of_the_kind_and_the_class_that_hold_it() {
    // `leaf_subtype` is the widest question the trait asks: is this leaf's set
    // inside that leaf's. A literal against a scalar kind is read from the
    // value's own type, and against a class from `isinstance`.
    Python::attach(|py| {
        let seven = 7i64.into_pyobject(py).unwrap().into_any().unbind();
        let text = "ab".into_pyobject(py).unwrap().into_any().unbind();
        let integer = py.get_type::<PyInt>().into_any().unbind();
        let string = py.get_type::<PyString>().into_any().unbind();
        asking(py, vec![seven, text, integer, string], |oracle| {
            let literal = |slot| Schema::Literal(ConstIx::new(slot));
            let instance = Schema::Instance(ClassIx::new(2));
            assert_eq!(oracle.leaf_subtype(&literal(0), &Schema::Int), Some(true));
            assert_eq!(oracle.leaf_subtype(&literal(0), &Schema::Str), Some(false));
            assert_eq!(oracle.leaf_subtype(&literal(1), &Schema::Str), Some(true));
            // An `int` literal is an instance of `int`, and a `str` is not.
            assert_eq!(oracle.leaf_subtype(&literal(0), &instance), Some(true));
            assert_eq!(oracle.leaf_subtype(&literal(1), &instance), Some(false));
            // A class against a class is subclassing, which is the other arm.
            let text_class = Schema::Instance(ClassIx::new(3));
            assert_eq!(oracle.leaf_subtype(&instance, &instance), Some(true));
            assert_eq!(oracle.leaf_subtype(&instance, &text_class), Some(false));
            // And a bare *kind* on the left is declined rather than answered.
            // A kind is the core's own partition; what the core asks the
            // bindings is about the values it cannot see, and `Int` is not one
            // of those. Reading the decline as a refutation here would make
            // every such pair refute.
            assert_eq!(oracle.leaf_subtype(&Schema::Int, &instance), None);
        });
    });
}

/// A literal is asked of a pattern refinement by walking a schema no
/// validator's index was built for: the probe carries an empty index, so the
/// walk compiles each pattern where it meets one. A walk that read a pattern
/// missing from the index as no match would refute an inclusion that holds.
#[test]
fn a_literal_is_asked_of_a_pattern_the_probe_compiles_itself() {
    Python::attach(|py| {
        let text = "abc".into_pyobject(py).unwrap().into_any().unbind();
        asking(py, vec![text], |oracle| {
            let literal = Schema::Literal(ConstIx::new(0));
            let matching = |pattern: &str| Schema::Refine {
                base: Schema::Str.into(),
                constraints: vec![valgebra_core::Constraint::Regex(pattern.to_owned())].into(),
            };
            assert_eq!(oracle.leaf_subtype(&literal, &matching("a.*")), Some(true));
            assert_eq!(oracle.leaf_subtype(&literal, &matching("z.*")), Some(false));
        });
    });
}

/// The values of a subject are asked in three answers: a refusal of one
/// decides, whatever a value before it stopped on, and a stop with no refusal
/// beside it decides nothing -- the walk did not put that value outside.
#[test]
fn a_value_the_walk_stopped_on_is_neither_admitted_nor_refused() {
    Python::attach(|py| {
        asking(py, Vec::new(), |oracle| {
            // A list of a placeholder stops on each item; an int is admitted,
            // and a str is refused by both branches.
            let stopping = Schema::Union(
                vec![
                    Schema::Int,
                    Schema::list(valgebra_core::SeqShape::homogeneous(Schema::SelfRef(0))),
                ]
                .into(),
            );
            let one = 1i64.into_pyobject(py).unwrap().into_any();
            let two = 2i64.into_pyobject(py).unwrap().into_any();
            let listed = PyList::new(py, [1i64]).unwrap().into_any();
            let word = "x".into_pyobject(py).unwrap().into_any();
            assert_eq!(
                oracle.admits_every(&stopping, &[one.clone(), two]),
                Some(true)
            );
            assert_eq!(oracle.admits_every(&stopping, &[one, listed.clone()]), None);
            assert_eq!(
                oracle.admits_every(&stopping, &[listed.clone(), word.clone()]),
                Some(false)
            );
            assert_eq!(oracle.admits_every(&stopping, &[word, listed]), Some(false));
        });
    });
}

/// A float bound and a `Decimal` one are ordered as the `Decimal` the float
/// equals, so a `FloatOperation` trap in the thread's context moves no order;
/// and a `Decimal` bound is read into the floats beside it under the trap as
/// outside it.
#[test]
fn a_float_and_a_decimal_bound_are_ordered_whatever_the_context() {
    Python::attach(|py| {
        let decimal = py.import("decimal").unwrap();
        let five_eighths = decimal
            .getattr("Decimal")
            .unwrap()
            .call1(("0.625",))
            .unwrap()
            .unbind();
        let quarter = 0.25_f64.into_pyobject(py).unwrap().into_any().unbind();
        let context = decimal.call_method0("localcontext").unwrap();
        let trapped = context.call_method0("__enter__").unwrap();
        trapped
            .getattr("traps")
            .unwrap()
            .set_item(decimal.getattr("FloatOperation").unwrap(), true)
            .unwrap();
        asking(py, vec![quarter, five_eighths], |oracle| {
            assert_eq!(
                oracle.compare(OperandIx::new(0), OperandIx::new(1)),
                Some(core::cmp::Ordering::Less)
            );
            assert_eq!(
                oracle.compare(OperandIx::new(1), OperandIx::new(0)),
                Some(core::cmp::Ordering::Greater)
            );
            assert!(
                oracle.rational(1).is_some(),
                "the Decimal is read under the trap"
            );
        });
        context
            .call_method1("__exit__", (py.None(), py.None(), py.None()))
            .unwrap();
    });
}

// THEORY: semantic-subtyping
/// A value refutes an inclusion only where the subject admits it and the
/// supertype refuses it, each walk finishing: one outside the subject is no
/// value of the difference, and one a walk stopped on is no value outside.
#[test]
fn a_value_refutes_only_from_inside_the_subject() {
    Python::attach(|py| {
        let five = 5i64.into_pyobject(py).unwrap().into_any().unbind();
        asking(py, vec![five], |oracle| {
            let from_five = Schema::Refine {
                base: Schema::Int.into(),
                constraints: vec![valgebra_core::Constraint::Ge(OperandIx::new(0))].into(),
            };
            let zero = 0i64.into_pyobject(py).unwrap().into_any();
            let six = 6i64.into_pyobject(py).unwrap().into_any();
            // `0` is refused by both sides, so it refutes nothing; `6` is a
            // member refused by the bottom.
            assert!(!oracle.finds_outside(&from_five, &Schema::Nothing, &zero));
            assert!(oracle.finds_outside(&from_five, &Schema::Nothing, &six));
            // A supertype admitting it is no refutation, and neither is one that
            // stops on it.
            assert!(!oracle.finds_outside(&from_five, &Schema::Int, &six));
            let stopping = Schema::Union(
                vec![
                    Schema::Str,
                    Schema::list(valgebra_core::SeqShape::homogeneous(Schema::SelfRef(0))),
                ]
                .into(),
            );
            let listed = PyList::new(py, [1i64]).unwrap().into_any();
            let any_list = Schema::list(valgebra_core::SeqShape::homogeneous(Schema::ANYTHING));
            assert!(!oracle.finds_outside(&any_list, &stopping, &listed));
        });
    });
}

/// Each constant of a table is asked of one pattern the probe compiles once:
/// the query keeps it for every constant after the first, and drops it with
/// the oracle.
#[test]
fn a_table_asked_of_one_pattern_compiles_it_once_a_query() {
    Python::attach(|py| {
        let texts = ["a0", "a1", "b2"]
            .into_iter()
            .map(|text| text.into_pyobject(py).unwrap().into_any().unbind())
            .collect();
        asking(py, texts, |oracle| {
            let words = Schema::Refine {
                base: Schema::Str.into(),
                constraints: vec![valgebra_core::Constraint::Regex("a0|a1".to_owned())].into(),
            };
            let admitted = [0, 1, 2]
                .map(|slot| oracle.leaf_subtype(&Schema::Literal(ConstIx::new(slot)), &words));
            assert_eq!(admitted, [Some(true), Some(true), Some(false)]);
            assert_eq!(crate::check::unindexed_held(), 1);
        });
        assert_eq!(
            crate::check::unindexed_held(),
            0,
            "the query's patterns go with its oracle"
        );
    });
}

#[test]
fn a_literal_reports_the_kind_its_value_has() {
    // `literal_kind` places a constant in the partition. A `bool` is its own
    // kind rather than an integer, which is the distinction every rule that
    // reads a literal union rests on.
    Python::attach(|py| {
        let values = vec![
            py.None(),
            true.into_pyobject(py)
                .unwrap()
                .to_owned()
                .into_any()
                .unbind(),
            7i64.into_pyobject(py).unwrap().into_any().unbind(),
            "ab".into_pyobject(py).unwrap().into_any().unbind(),
            // A class is not a scalar: the oracle declines rather than guessing.
            py.get_type::<PyInt>().into_any().unbind(),
        ];
        asking(py, values, |oracle| {
            let kind = |slot| oracle.literal_kind(ConstIx::new(slot));
            assert_eq!(kind(0), Some(Kind::NoneType));
            assert_eq!(kind(1), Some(Kind::Bool));
            assert_eq!(kind(2), Some(Kind::Int));
            assert_eq!(kind(3), Some(Kind::Str));
            assert_eq!(kind(4), None, "a class has no scalar kind to report");
        });
    });
}

#[test]
fn a_literal_of_no_kind_has_neither_a_scalar_nor_a_container_type() {
    // `literal_of_no_kind` is the positive fact `literal_kind`'s `None` does
    // not state: a scalar and a container are each of a kind, so neither
    // is of none, while a class or a plain instance is.
    Python::attach(|py| {
        let values = [
            "7",
            "(1,)",
            "[1]",
            "{1: 2}",
            "{1}",
            "frozenset({1})",
            "int",
            "object()",
        ]
        .into_iter()
        .map(|source| built(py, source).unbind())
        .collect();
        asking(py, values, |oracle| {
            let of_no_kind = |slot| oracle.literal_of_no_kind(ConstIx::new(slot));
            assert!(!of_no_kind(0), "an int is of its kind");
            // One container of each type, so each type's own test is read.
            for (slot, container) in [(1, "tuple"), (2, "list"), (3, "dict"), (4, "set")] {
                assert!(!of_no_kind(slot), "a {container} is of its kind");
            }
            assert!(!of_no_kind(5), "a frozenset is of its kind");
            assert!(of_no_kind(6), "a class is of no kind");
            assert!(of_no_kind(7), "a plain instance is of no kind");
            assert!(!of_no_kind(8), "a slot past the pool states nothing");
        });
    });
}

#[test]
fn an_operand_reports_the_kind_its_value_has() {
    // `operand_kind` reads a bound or a step as `literal_kind` reads a
    // constant, and at any size: an `int` past the machine word is an `int`,
    // which the pooled operand carries as a bound's integers within `2**1024`,
    // as a machine integer within `i128` and a wide one past it, and not past
    // `2**1024`. A number of no builtin kind declines, which is what keeps two
    // steps apart that `%` reads apart.
    Python::attach(|py| {
        let values = vec![
            true.into_pyobject(py)
                .unwrap()
                .to_owned()
                .into_any()
                .unbind(),
            7i64.into_pyobject(py).unwrap().into_any().unbind(),
            0.5f64.into_pyobject(py).unwrap().into_any().unbind(),
            built(py, "2**70").unbind(),
            built(py, "__import__('fractions').Fraction(1, 2)").unbind(),
            built(py, "2**121").unbind(),
            built(py, "2**200").unbind(),
            built(py, "2**1024").unbind(),
            built(py, "2**1024 - 1").unbind(),
            built(py, "-(2**1024 - 1)").unbind(),
        ];
        asking(py, values, |oracle| {
            let kind = |slot| oracle.operand_kind(OperandIx::new(slot));
            assert_eq!(kind(0), Some(Kind::Bool));
            assert_eq!(kind(1), Some(Kind::Int));
            assert_eq!(kind(2), Some(Kind::Float));
            assert_eq!(kind(3), Some(Kind::Int));
            let wide = 2.0_f64.powi(70);
            assert_eq!(
                oracle.operand(OperandIx::new(3)),
                Some(Operand::Rational {
                    floor: WideInt::Small(1 << 70),
                    ceil: WideInt::Small(1 << 70),
                    below: wide,
                    above: wide,
                }),
                "past the word, as a bound reads it"
            );
            assert_eq!(kind(5), Some(Kind::Int));
            let at = 2.0_f64.powi(121);
            assert_eq!(
                oracle.operand(OperandIx::new(5)),
                Some(Operand::Rational {
                    floor: WideInt::Small(1 << 121),
                    ceil: WideInt::Small(1 << 121),
                    below: at,
                    above: at,
                }),
                "past 2**120, within i128"
            );
            let past: num_bigint::BigInt = num_bigint::BigInt::from(1) << 200;
            let at = 2.0_f64.powi(200);
            assert_eq!(
                oracle.operand(OperandIx::new(6)),
                Some(Operand::Rational {
                    floor: WideInt::from_big(past.clone()),
                    ceil: WideInt::from_big(past),
                    below: at,
                    above: at,
                }),
                "past i128, as a wide integer"
            );
            assert_eq!(oracle.operand(OperandIx::new(7)), None, "past 2**1024");
            // Past the largest float, whose `float()` overflows, the floats
            // beside it are the largest and the infinity.
            let last = num_bigint::BigInt::from(1) << 1024_u32;
            let last = WideInt::from_big(last - 1);
            assert_eq!(
                oracle.operand(OperandIx::new(8)),
                Some(Operand::Rational {
                    floor: last.clone(),
                    ceil: last.clone(),
                    below: f64::MAX,
                    above: f64::INFINITY,
                }),
                "1024 bits, past the largest float"
            );
            let negated = WideInt::from_big(-last.to_big());
            assert_eq!(
                oracle.operand(OperandIx::new(9)),
                Some(Operand::Rational {
                    floor: negated.clone(),
                    ceil: negated,
                    below: f64::NEG_INFINITY,
                    above: f64::MIN,
                }),
                "1024 bits, below the least float"
            );
            assert_eq!(kind(4), None, "a fraction has no builtin kind");
            assert_eq!(kind(99), None, "an index the pool does not hold");
        });
    });
}

/// An interval the query asked is read once and kept: the same operands and
/// strictness answer from what was kept, another strictness is its own
/// interval, and a decline is not kept, so it is read again.
#[test]
fn an_interval_asked_twice_is_read_once() {
    Python::attach(|py| {
        let values = ["2.1", "2.9", "__import__('decimal').Decimal('1e4300')"]
            .into_iter()
            .map(|source| built(py, source).unbind())
            .collect();
        asking(py, values, |oracle| {
            let between = |lo, lo_strict, hi, hi_strict| {
                oracle.no_int_between(OperandIx::new(lo), lo_strict, OperandIx::new(hi), hi_strict)
            };
            assert_eq!(between(0, true, 1, true), Some(true));
            assert_eq!(between(0, true, 1, true), Some(true));
            assert_eq!(oracle.intervals.borrow().len(), 1, "one interval kept");
            assert_eq!(between(0, false, 1, false), Some(true));
            assert_eq!(oracle.intervals.borrow().len(), 2, "its own interval");
            assert_eq!(between(2, false, 2, false), None);
            assert_eq!(oracle.intervals.borrow().len(), 2, "a decline is not kept");
        });
    });
}

#[test]
fn a_decimal_bound_past_the_rounded_digits_is_not_rounded() {
    // Rounding a `Decimal` to an `int` takes time quadratic in its digits, so
    // the integer-interval rule rounds none whose leading digit sits at
    // `ROUNDED_DIGITS` or past it: one place below, the bound is rounded and
    // the interval it closes holds its integer; at it, the rule declines,
    // whichever end of the interval the bound closes. A
    // `Fraction` rounds in linear time and is rounded at any size.
    Python::attach(|py| {
        let values = [
            "__import__('decimal').Decimal('2.1')",
            "__import__('decimal').Decimal('2.9')",
            "__import__('decimal').Decimal('1e4299')",
            "__import__('decimal').Decimal('1e4300')",
            "__import__('fractions').Fraction(10**5000, 3)",
        ]
        .into_iter()
        .map(|source| built(py, source).unbind())
        .collect();
        asking(py, values, |oracle| {
            let between = |lo, lo_strict, hi, hi_strict| {
                oracle.no_int_between(OperandIx::new(lo), lo_strict, OperandIx::new(hi), hi_strict)
            };
            assert_eq!(
                between(0, true, 1, true),
                Some(true),
                "no integer in (2.1, 2.9)"
            );
            assert_eq!(between(2, false, 2, false), Some(false), "10**4299 is one");
            assert_eq!(between(3, false, 3, false), None, "10**4300 is not rounded");
            assert_eq!(between(0, true, 3, false), None, "nor as the upper bound");
            assert_eq!(between(3, true, 1, false), None, "nor as the lower one");
            assert_eq!(
                between(4, false, 4, false),
                Some(true),
                "a fraction is rounded"
            );
        });
    });
}

#[test]
fn a_fraction_or_a_decimal_operand_is_read_at_its_floor_and_its_ceiling() {
    // Python compares an `int` and a `float` with either exactly, so the integers
    // and the floats around one are what a bound reads. Only the two classes the
    // standard library binds, with a finite value within `2**1024` of zero: a
    // subclass, an infinity, a NaN and a value past the range are not read. `0.1`
    // lands above its decimal and `Fraction(1, 3)` below its own, `1e-400` rounds
    // to zero, whose next float is the least there is, `1e30`, past the integers
    // an `i64` holds, lands below the float nearest it, and `1e40`, past those
    // an `i128` holds, is read as a wide integer.
    Python::attach(|py| {
        let values = [
            "__import__('fractions').Fraction(-3, 2)",
            "__import__('decimal').Decimal('2.0')",
            "__import__('decimal').Decimal('0.25')",
            "__import__('decimal').Decimal('0.1')",
            "__import__('fractions').Fraction(1, 3)",
            "__import__('decimal').Decimal('1e-400')",
            "__import__('decimal').Decimal('Infinity')",
            "__import__('decimal').Decimal('NaN')",
            "__import__('decimal').Decimal('1e40')",
            "type('Mine', (__import__('fractions').Fraction,), {})(1, 2)",
            "__import__('decimal').Decimal('1e30')",
            "__import__('decimal').Decimal('1e400')",
        ]
        .into_iter()
        .map(|source| built(py, source).unbind())
        .collect();
        asking(py, values, |oracle| {
            let read = |slot| oracle.operand(OperandIx::new(slot));
            let rational = |floor: i128, ceil: i128, below, above| {
                Some(Operand::Rational {
                    floor: WideInt::Small(floor),
                    ceil: WideInt::Small(ceil),
                    below,
                    above,
                })
            };
            assert_eq!(read(0), rational(-2, -1, -1.5, -1.5));
            assert_eq!(read(1), rational(2, 2, 2.0, 2.0));
            assert_eq!(read(2), rational(0, 1, 0.25, 0.25));
            assert_eq!(read(3), rational(0, 1, 0.1_f64.next_down(), 0.1));
            let third = 1.0_f64 / 3.0;
            assert_eq!(read(4), rational(0, 1, third, third.next_up()));
            assert_eq!(read(5), rational(0, 1, 0.0, 0.0_f64.next_up()));
            for slot in [6, 7, 9, 11] {
                assert_eq!(read(slot), None, "the operand at {slot} is not read");
            }
            let wide = WideInt::from_big(num_bigint::BigInt::from(10).pow(40));
            assert_eq!(
                read(8),
                Some(Operand::Rational {
                    floor: wide.clone(),
                    ceil: wide,
                    below: 1e40_f64.next_down(),
                    above: 1e40,
                })
            );
            let tens = 10_i128.pow(30);
            assert_eq!(read(10), rational(tens, tens, 1e30_f64.next_down(), 1e30));
        });
    });
}

#[test]
fn two_constants_are_disjoint_unless_they_are_the_same_value() {
    // `literals_disjoint`: do these two singletons share a value. Two `1`s do;
    // `1` and `True` do not, although `1 == True` -- the pool reads a constant
    // by its exact type, and a rule that believed `==` would make `Literal[1]`
    // admit `True`.
    Python::attach(|py| {
        let values = vec![
            1i64.into_pyobject(py).unwrap().into_any().unbind(),
            1i64.into_pyobject(py).unwrap().into_any().unbind(),
            2i64.into_pyobject(py).unwrap().into_any().unbind(),
            true.into_pyobject(py)
                .unwrap()
                .to_owned()
                .into_any()
                .unbind(),
        ];
        asking(py, values, |oracle| {
            let pair = |a, b| oracle.literals_disjoint(ConstIx::new(a), ConstIx::new(b));
            assert_eq!(pair(0, 1), Some(false), "the same value, twice");
            assert_eq!(pair(0, 2), Some(true), "1 and 2 share nothing");
            assert_eq!(pair(0, 3), Some(true), "1 is not True");
        });
    });
}

#[test]
fn two_sets_of_constants_are_disjoint_when_no_member_is_shared() {
    // `literal_sets_disjoint` is the same relation over two *sets*, which is
    // the form the core asks when it compares a union with a union: member by
    // member is quadratic in this call, and an implementor that can hash its
    // constants answers in one pass. Both edges and the empty case.
    Python::attach(|py| {
        let values: Vec<_> = (1..=4)
            .map(|n| i64::from(n).into_pyobject(py).unwrap().into_any().unbind())
            .collect();
        asking(py, values, |oracle| {
            let ix = |slots: &[usize]| -> Vec<ConstIx> {
                slots.iter().map(|slot| ConstIx::new(*slot)).collect()
            };
            let sets = |a: &[usize], b: &[usize]| oracle.literal_sets_disjoint(&ix(a), &ix(b));
            assert_eq!(
                sets(&[0, 1], &[2, 3]),
                Some(true),
                "one-two against three-four"
            );
            assert_eq!(sets(&[0, 1], &[1, 2]), Some(false), "2 is in both");
            assert_eq!(sets(&[0], &[0]), Some(false), "one shared member");
            // A set with nothing in it shares nothing with anything, itself
            // included: the empty set is disjoint from every set.
            assert_eq!(sets(&[], &[0, 1]), Some(true));
            assert_eq!(sets(&[], &[]), Some(true));
        });
    });
}

#[test]
fn two_sets_of_constants_are_paired_where_they_share_a_value() {
    // `literals_paired` names the pairs of positions whose constants share a
    // value, by `(type, value)` as a literal reads its constant: `1` pairs with
    // another `1` and with neither `True` nor `1.0`, a word with an equal word,
    // and the one `nan` in both sets with nothing, being no literal's value. A
    // constant whose equality is its own declines the whole question.
    Python::attach(|py| {
        let values: Vec<Py<PyAny>> = built(
            py,
            "[1, True, 1.0, 'a', float('nan'), int('1'), 2, 'a' * 1,\
              type('Own', (), {'__eq__': lambda self, other: True,\
                               '__hash__': lambda self: 0})()]",
        )
        .try_iter()
        .unwrap()
        .map(|value| value.unwrap().unbind())
        .collect();
        asking(py, values, |oracle| {
            let ix = |slots: &[usize]| -> Vec<ConstIx> {
                slots.iter().map(|slot| ConstIx::new(*slot)).collect()
            };
            let paired = |a: &[usize], b: &[usize]| oracle.literals_paired(&ix(a), &ix(b));
            assert_eq!(
                paired(&[0, 3, 4], &[1, 2, 5, 7, 4, 6]),
                Some(vec![(0, 2), (1, 3)])
            );
            assert_eq!(paired(&[0], &[]), Some(vec![]), "nothing to pair with");
            assert_eq!(paired(&[0], &[8]), None, "an equality of its own");
            assert_eq!(paired(&[8], &[0]), None);
        });
    });
}

// THEORY: a-constant-is-the-values-equal-to-it
#[test]
fn a_constant_unequal_to_itself_is_shared_by_no_two_sets() {
    // `Literal[nan]` denotes no value, since `nan == nan` is false, so the
    // one `nan` object in two tables is no value they share -- although a set
    // finds it there, by identity, before it asks `==`. The pair form answers
    // the same of the constant against itself.
    Python::attach(|py| {
        let values = vec![
            f64::NAN.into_pyobject(py).unwrap().into_any().unbind(),
            1.0f64.into_pyobject(py).unwrap().into_any().unbind(),
        ];
        asking(py, values, |oracle| {
            let ix = |slots: &[usize]| -> Vec<ConstIx> {
                slots.iter().map(|slot| ConstIx::new(*slot)).collect()
            };
            let sets = |a: &[usize], b: &[usize]| oracle.literal_sets_disjoint(&ix(a), &ix(b));
            assert_eq!(sets(&[0], &[0]), Some(true), "nan is no value");
            assert_eq!(sets(&[0, 1], &[0]), Some(true), "nor beside 1.0");
            assert_eq!(sets(&[0, 1], &[0, 1]), Some(false), "1.0 is shared");
            assert_eq!(
                oracle.literals_disjoint(ConstIx::new(0), ConstIx::new(0)),
                Some(true),
                "the pair form reads it so"
            );
        });
    });
}

#[test]
fn each_text_is_walked_as_a_str_of_the_schema() {
    // `strings_admitted` puts texts the core holds to the walk a validator of
    // the schema runs, one answer a text in the order given: a literal admits
    // its own text alone, and `str` every text.
    Python::attach(|py| {
        let values = vec!["ab".into_pyobject(py).unwrap().into_any().unbind()];
        asking(py, values, |oracle| {
            let literal = Schema::Literal(ConstIx::new(0));
            assert_eq!(
                oracle.strings_admitted(&literal, &["ab", "a", ""]),
                Some(vec![true, false, false])
            );
            assert_eq!(
                oracle.strings_admitted(&Schema::Str, &["ab", "a"]),
                Some(vec![true, true])
            );
            assert_eq!(
                oracle.strings_admitted(&Schema::Int, &["1"]),
                Some(vec![false])
            );
        });
    });
}

#[test]
fn a_bound_is_ordered_only_as_the_walk_reads_it() {
    // `compare` and `no_int_between` read two operands by `==`, the order and
    // rounding; the walk reads a builtin subclass's operand through the
    // builtin's storage, or through the reflected method a subclass overrides.
    // A subclass keeping the builtin's methods is read alike and answered; one
    // with its own equality or order is declined, and so is a class of no
    // builtin that is not one of the standard library's value types.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(\
             values=[type('Kept', (int,), {})(1), 8,\
                     type('Mod7', (int,), {'__eq__': lambda s, o: (int(s) - int(o)) % 7 == 0,\
                                           '__hash__': lambda s: int(s) % 7})(1),\
                     type('RevInt', (int,), {'__lt__': lambda s, o: int.__gt__(s, o),\
                                             '__gt__': lambda s, o: int.__lt__(s, o)})(5),\
                     3,\
                     type('Own', (), {'__eq__': lambda s, o: True, '__hash__': lambda s: 0,\
                                      '__lt__': lambda s, o: True,\
                                      '__gt__': lambda s, o: True})(),\
                     __import__('fractions').Fraction(5, 2)],\
         )";
        let values: Vec<Py<PyAny>> = built(py, source)
            .getattr("values")
            .unwrap()
            .try_iter()
            .unwrap()
            .map(|value| value.unwrap().unbind())
            .collect();
        asking(py, values, |oracle| {
            let cmp = |a, b| oracle.compare(OperandIx::new(a), OperandIx::new(b));
            assert_eq!(
                cmp(0, 1),
                Some(core::cmp::Ordering::Less),
                "kept, against 8"
            );
            assert_eq!(cmp(2, 1), None, "Mod7(1) == 8 to its own ==, 1 to the walk");
            assert_eq!(cmp(1, 2), None);
            assert_eq!(cmp(3, 4), None, "RevInt's order is its own");
            assert_eq!(cmp(5, 1), None, "a class of its own orders as unknown");
            assert_eq!(
                cmp(6, 1),
                Some(core::cmp::Ordering::Less),
                "a Fraction, the standard library's"
            );
            let between =
                |lo, hi| oracle.no_int_between(OperandIx::new(lo), true, OperandIx::new(hi), true);
            assert_eq!(between(0, 4), Some(false), "2 lies between Kept(1) and 3");
            assert_eq!(
                between(4, 3),
                None,
                "RevInt rounds as an int and orders backwards"
            );
            assert_eq!(between(2, 4), None);
        });
    });
}

/// The values the list `values` holds, written where `at(2026, 11, 1, zone=z)` is
/// a `datetime`, `zone(rule)` the `ZoneInfo` of a POSIX rule, read from no zone
/// database, and `Own` a `tzinfo` class of the program's own. The rule `ZON0` is
/// the one a zone keeping one offset has.
fn dated(py: Python<'_>, values: &str) -> Vec<Py<PyAny>> {
    let names = PyDict::new(py);
    let source = c"
import datetime as dt, io, ipaddress as ip, zoneinfo

utc = dt.timezone.utc

def at(*when, zone=None, fold=0):
    return dt.datetime(*when, tzinfo=zone, fold=fold)

def zone(rule):
    header = b'TZif2' + bytes(15) + bytes([0] * 19 + [1] + [0] * 3 + [4])
    block = header + bytes(6) + b'ZON\\0'
    return zoneinfo.ZoneInfo.from_file(io.BytesIO(block * 2 + b'\\n' + rule + b'\\n'))

class Own(dt.tzinfo):
    def utcoffset(self, when):
        return dt.timedelta(0)

new_york = zone(b'EST5EDT,J67,J305')
rome = zone(b'CET-1CEST,J88,J298/3')
";
    py.run(source, Some(&names), None).expect("the names");
    let values = CString::new(values).expect("no interior nul");
    let values = py.eval(&values, Some(&names), None).expect("the values");
    values.extract().expect("a list")
}

// THEORY: a-refinement-narrows-its-base
#[test]
fn two_datetimes_are_ordered_where_every_zone_orders_them_alike() {
    // A value is read by the clock beside a bound of its own zone and by the
    // instant beside any other. In New York the clock goes back at 02:00 on
    // 2026-11-01: 01:30 is 05:30 UTC and an hour later 06:30 UTC.
    Python::attach(|py| {
        let values = dated(
            py,
            "[at(2026, 11, 1, 1, 30, zone=new_york),\
              at(2026, 11, 1, 1, 30, zone=new_york, fold=1),\
              at(2026, 11, 1, 1, 15, zone=new_york, fold=1),\
              at(2026, 11, 1, 5, 45, zone=utc),\
              at(2026, 11, 3, 5, 30, zone=utc),\
              at(2026, 11, 3, 5, 29, zone=utc),\
              *[at(2026, 11, 1, 5, minute, zone=zone(b'ZON0')) for minute in (45, 46)],\
              at(2026, 11, 1, 5, 45), at(2026, 11, 1, 5, 46),\
              *[at(year, 11, 1, zone=own) for own in [Own()] for year in (2026, 2030)],\
              at(2026, 11, 2, zone=new_york), at(2026, 11, 2, zone=rome)]",
        );
        asking(py, values, |oracle| {
            use core::cmp::Ordering::{Equal, Less};
            let both = |a: usize, b: usize| {
                let cmp = |a, b| oracle.compare(OperandIx::new(a), OperandIx::new(b));
                let order = cmp(a, b);
                assert_eq!(cmp(b, a), order.map(core::cmp::Ordering::reverse));
                order
            };
            assert_eq!(both(0, 0), Some(Equal), "one bound");
            assert_eq!(both(0, 1), None, "one clock time, two instants");
            assert_eq!(both(0, 2), None, "the clock and the instant disagree");
            assert_eq!(both(2, 1), Some(Less), "two of the second hour");
            assert_eq!(both(0, 12), Some(Less), "one zone, past the change");
            assert_eq!(both(0, 3), None, "a changing clock beside another zone");
            assert_eq!(both(12, 13), None, "two changing clocks");
            assert_eq!(both(0, 4), Some(Less), "two days apart");
            assert_eq!(both(0, 5), None, "a minute under two days");
            assert_eq!(both(3, 6), Some(Equal), "two zones of one offset each");
            assert_eq!(both(3, 7), Some(Less));
            assert_eq!(both(6, 7), Some(Less));
            assert_eq!(both(8, 9), Some(Less), "two of no zone");
            assert_eq!(both(8, 3), None, "one of no zone beside one of a zone");
            assert_eq!(both(10, 11), None, "a zone of the program's own");
            assert_eq!(both(3, 11), None);
        });
    });
}

// THEORY: a-refinement-narrows-its-base
#[test]
fn two_operands_each_past_the_other_are_not_ordered() {
    // An `IPv6Address` reads its scope in `==` and not in `<`, so of one
    // address in two scopes each is greater than the other.
    Python::attach(|py| {
        let values = dated(
            py,
            "[ip.ip_address(a) for a in ('::1', '::1%a', '::1%b', '::2%a')]\
             + [ip.ip_interface(a) for a in ('::1/64', '::1%a/64', '::2/64')]",
        );
        asking(py, values, |oracle| {
            use core::cmp::Ordering::{Equal, Greater, Less};
            let cmp = |a, b| oracle.compare(OperandIx::new(a), OperandIx::new(b));
            for (a, b) in [(0, 1), (1, 0), (1, 2), (2, 1), (4, 5), (5, 4)] {
                assert_eq!(cmp(a, b), None, "{a} beside {b}");
            }
            assert_eq!(cmp(1, 1), Some(Equal));
            assert_eq!(cmp(1, 3), Some(Less), "two addresses, whatever the scope");
            assert_eq!(cmp(3, 0), Some(Greater));
            assert_eq!(cmp(6, 5), Some(Greater));
        });
    });
}

#[test]
fn a_list_or_a_tuple_bound_is_ordered_with_no_other() {
    // A sequence orders by its items, and a value's item may equal one bound's
    // and order against nothing, so `compare` declines a list or a tuple
    // operand; two sets order by inclusion, which raises for no value.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(values=[[2], [1], (2,), (1,), {1, 2}, {1}])";
        let values: Vec<Py<PyAny>> = built(py, source)
            .getattr("values")
            .unwrap()
            .try_iter()
            .unwrap()
            .map(|value| value.unwrap().unbind())
            .collect();
        asking(py, values, |oracle| {
            let cmp = |a, b| oracle.compare(OperandIx::new(a), OperandIx::new(b));
            assert_eq!(cmp(0, 1), None, "two lists");
            assert_eq!(cmp(2, 3), None, "two tuples");
            assert_eq!(cmp(1, 0), None);
            assert_eq!(cmp(4, 5), Some(core::cmp::Ordering::Greater), "two sets");
        });
    });
}

#[test]
fn two_bounds_are_ordered_where_python_orders_them() {
    // `compare` orders two refinement operands. Python orders numbers with
    // numbers and text with text and raises across the two, and a bound whose
    // operand is in another group than its base compares nothing -- so the
    // oracle declines rather than inventing an order.
    Python::attach(|py| {
        let values = vec![
            1i64.into_pyobject(py).unwrap().into_any().unbind(),
            2i64.into_pyobject(py).unwrap().into_any().unbind(),
            1i64.into_pyobject(py).unwrap().into_any().unbind(),
            "ab".into_pyobject(py).unwrap().into_any().unbind(),
        ];
        asking(py, values, |oracle| {
            let cmp = |a, b| oracle.compare(OperandIx::new(a), OperandIx::new(b));
            assert_eq!(cmp(0, 1), Some(core::cmp::Ordering::Less));
            assert_eq!(cmp(1, 0), Some(core::cmp::Ordering::Greater));
            assert_eq!(cmp(0, 2), Some(core::cmp::Ordering::Equal));
            assert_eq!(cmp(0, 3), None, "an int and a str order nothing");
        });
    });
}

#[test]
fn a_class_admits_the_kind_its_layout_lays_down() {
    // `class_admits_kind`: can a value of this kind be an instance of that
    // class. Read from the layout, because a class deriving from a builtin
    // holds that builtin's kind and no other, and a subclass cannot escape it.
    //
    // The declines are the half that matters. A class laying down no layout is
    // declined rather than refused: its own instances are plain objects, but
    // `isinstance` reads the subtree beneath it and a subclass may derive from
    // a builtin as well.
    Python::attach(|py| {
        let module = "types.SimpleNamespace(\
             plain=type('Plain', (), {}),\
             from_str=type('FromStr', (str,), {}),\
         )";
        let built = built(py, module);
        let plain = built.getattr("plain").unwrap().unbind();
        let from_str = built.getattr("from_str").unwrap().unbind();
        let integer = py.get_type::<PyInt>().into_any().unbind();
        asking(py, vec![integer, from_str, plain], |oracle| {
            let admits = |slot, kind| oracle.class_admits_kind(ClassIx::new(slot), kind);
            assert_eq!(admits(0, Kind::Int), Some(true), "int holds ints");
            assert_eq!(admits(0, Kind::Str), Some(false), "and holds no str");
            assert_eq!(admits(1, Kind::Str), Some(true), "a str subclass is str");
            assert_eq!(admits(1, Kind::Int), Some(false));
            // The decline: a plain class lays down no layout, and a subclass of
            // it may still derive from a builtin.
            assert_eq!(admits(2, Kind::Str), None, "a plain class is not read");
        });
    });
}

#[test]
fn a_layout_and_a_slot_are_read_from_what_python_laid_down() {
    // Python lays a class's slots down when it makes the class, and lays its
    // instances out along `__base__`. `__slots__` assigned afterwards lays
    // nothing down; a slot whose descriptor an assignment replaced reads the
    // class's value, as one written in the body does; and a metaclass's `mro()`
    // leaving `int` out of the order leaves every instance an `int`.
    Python::attach(|py| {
        let program = r"class Late:
    pass
Late.__slots__ = ('x',)
class Slotted:
    __slots__ = ('y',)
class LeaveInt(type):
    def mro(cls):
        return [cls, object]
class Cint(int, metaclass=LeaveInt):
    pass
class Replaced:
    __slots__ = ('x',)
Replaced.x = 's'
class Written:
    __slots__ = ()
    x = 's'
";
        let module = PyModule::from_code(
            py,
            &CString::new(program).expect("no interior nul"),
            c"layouts.py",
            c"layouts",
        )
        .expect("the module compiles");
        let classes: Vec<Py<PyAny>> = ["Late", "Slotted", "Cint", "Replaced", "Written"]
            .iter()
            .map(|name| module.getattr(*name).expect("the class").unbind())
            .collect();
        asking(py, classes, |oracle| {
            let admits = |slot, kind| oracle.class_admits_kind(ClassIx::new(slot), kind);
            assert_eq!(
                admits(0, Kind::Str),
                None,
                "a late __slots__ lays nothing down"
            );
            assert_eq!(admits(1, Kind::Str), Some(false), "a slot laid down");
            assert_eq!(admits(2, Kind::Int), Some(true), "laid out on int");
            assert_eq!(admits(2, Kind::Str), Some(false));
            let reach = |slot: usize| oracle.attribute_reach(ClassIx::new(slot), "x");
            assert_eq!(
                reach(3),
                reach(4),
                "a replaced slot is the value replacing it"
            );
            assert_ne!(reach(3), Some(Reach::Anything));
        });
    });
}

#[test]
fn a_direct_instance_is_read_from_the_class_itself() {
    // `direct_instance_of_kind` asks about instances of *this* class rather
    // than of the subtree below it, so a plain class is answerable where
    // `class_admits_kind` declines: its own instances are plain objects.
    Python::attach(|py| {
        let built = built(
            py,
            "types.SimpleNamespace(plain=type('Plain', (), {}), from_str=type('FromStr', (str,), {}))",
        );
        let plain = built.getattr("plain").unwrap().unbind();
        let from_str = built.getattr("from_str").unwrap().unbind();
        asking(py, vec![plain, from_str], |oracle| {
            let direct = |slot, kind| oracle.direct_instance_of_kind(ClassIx::new(slot), kind);
            assert_eq!(
                direct(0, Kind::Str),
                Some(false),
                "a plain object is no str"
            );
            assert_eq!(direct(1, Kind::Str), Some(true));
            assert_eq!(direct(1, Kind::Int), Some(false));
        });
    });
}

#[test]
fn a_kind_derives_from_a_class_when_its_values_are_instances() {
    // `kind_derives_from` is the other direction: is every value of this kind
    // an instance of that class. `bool` derives from `int` because the typing
    // spec says a boolean is an integer, which is the relation this answer
    // exists to carry.
    Python::attach(|py| {
        let integer = py.get_type::<PyInt>().into_any().unbind();
        let text = py.get_type::<PyString>().into_any().unbind();
        let object = built(py, "type('O', (), {}).__mro__[1]").unbind();
        asking(py, vec![integer, text, object], |oracle| {
            let derives = |kind, slot| oracle.kind_derives_from(kind, ClassIx::new(slot));
            assert_eq!(derives(Kind::Int, 0), Some(true));
            assert_eq!(derives(Kind::Bool, 0), Some(true), "a bool is an int");
            assert_eq!(derives(Kind::Str, 0), Some(false));
            assert_eq!(derives(Kind::Str, 1), Some(true));
            assert_eq!(derives(Kind::Int, 2), Some(true), "everything is an object");
        });
    });
}

#[test]
fn an_atom_denotes_a_set_unless_the_class_decides_for_itself() {
    // `atom_denotes_a_set` asks whether an atom stands for a fixed set of
    // values at all. A class whose metaclass overrides `__instancecheck__`
    // answers `isinstance` with user code, so what it holds is not a property
    // of a value's type and no rule may reason about it.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(\
             plain=type('Plain', (), {}),\
             lying=type('Meta', (type,), {'__instancecheck__': lambda self, other: True})('Lying', (), {}),\
         )";
        let built = built(py, source);
        let plain = built.getattr("plain").unwrap().unbind();
        let lying = built.getattr("lying").unwrap().unbind();
        asking(py, vec![plain, lying], |oracle| {
            let atom = |slot| oracle.atom_denotes_a_set(&Schema::Instance(ClassIx::new(slot)));
            assert_eq!(
                atom(0),
                Some(true),
                "an ordinary class denotes its instances"
            );
            assert_eq!(
                atom(1),
                Some(false),
                "a class that answers for itself does not"
            );
            // A scalar kind is not an atom this reads. The question is about
            // a *class* -- whether `isinstance` against it is a property of a
            // value's type -- and a kind is the partition the core already
            // owns, so the oracle declines rather than agreeing.
            assert_eq!(oracle.atom_denotes_a_set(&Schema::Int), None);
        });
    });
}

#[test]
fn the_integers_between_two_bounds_are_counted_where_both_are_integers() {
    // `no_int_between` decides whether a pair of bounds admits an integer, and
    // it is the answer a contradiction between two bounds rests on. Its one
    // call site reads `== Some(true)`, so a decline and a refutation collapse
    // there -- which is why the `Some(false)` direction is the one a mutation
    // of it must not take, and why the rows below pin all three.
    Python::attach(|py| {
        let values = vec![
            1i64.into_pyobject(py).unwrap().into_any().unbind(),
            2i64.into_pyobject(py).unwrap().into_any().unbind(),
            5i64.into_pyobject(py).unwrap().into_any().unbind(),
            "ab".into_pyobject(py).unwrap().into_any().unbind(),
        ];
        asking(py, values, |oracle| {
            // Strict at both ends: the open interval between the two bounds.
            let open =
                |a, b| oracle.no_int_between(OperandIx::new(a), true, OperandIx::new(b), true);
            // Nothing strictly between 1 and 2.
            assert_eq!(open(0, 1), Some(true));
            // 2, 3 and 4 sit strictly between 1 and 5.
            assert_eq!(open(0, 2), Some(false));
            // A bound that is not an integer is not a bound this can count to.
            assert_eq!(open(0, 3), None);
            // Closed at both ends the same pair holds 1 and 2 themselves, so
            // the answer flips: the strictness is part of the question rather
            // than a detail of how it is asked.
            assert_eq!(
                oracle.no_int_between(OperandIx::new(0), false, OperandIx::new(1), false),
                Some(false)
            );
        });
    });
}

#[test]
fn one_step_divides_another_by_the_operator_the_walk_uses() {
    // `divides` settles an inclusion between two `MultipleOf` refinements
    // between the two steps, so its answer is about the operands and not about
    // any representation. Three answers, and each has a call site: `Some(true)`
    // proves the inclusion, `Some(false)` leaves it unproven, and `None` is a
    // pair `%` cannot be asked of at all.
    Python::attach(|py| {
        let values = vec![
            2500i64.into_pyobject(py).unwrap().into_any().unbind(),
            5000i64.into_pyobject(py).unwrap().into_any().unbind(),
            7i64.into_pyobject(py).unwrap().into_any().unbind(),
            0.125f64.into_pyobject(py).unwrap().into_any().unbind(),
            0.25f64.into_pyobject(py).unwrap().into_any().unbind(),
            "ab".into_pyobject(py).unwrap().into_any().unbind(),
            2.5f64.into_pyobject(py).unwrap().into_any().unbind(),
        ];
        asking(py, values, |oracle| {
            let divides = |s, m| oracle.divides(OperandIx::new(s), OperandIx::new(m));
            // Every multiple of 5,000 is a multiple of 2,500, and the size of
            // neither step enters into it.
            assert_eq!(divides(0, 1), Some(true));
            // And not the other way: 2,500 is a multiple of itself and not of
            // 5,000, which is what makes the answer a claim rather than a
            // symmetry.
            assert_eq!(divides(1, 0), Some(false));
            assert_eq!(divides(2, 0), Some(false));
            // A step divides itself, which is the reflexive row every
            // entailment rests on.
            assert_eq!(divides(0, 0), Some(true));
            // The operator is the operands', so a float step answers by float
            // division rather than by a rule about integers.
            assert_eq!(divides(3, 4), Some(true));
            assert_eq!(divides(4, 3), Some(false));
            // An `int` against a float step is answered by the float's
            // reflected `%`, as the walk's operator answers it.
            assert_eq!(divides(3, 1), Some(true));
            assert_eq!(divides(6, 2), Some(false));
            // A pair `%` cannot be asked of declines rather than guessing: a
            // string and a number raise, and the inclusion stays unproven.
            assert_eq!(divides(0, 5), None);
            assert_eq!(divides(5, 0), None);
            // An index the pool does not hold is not a question at all.
            assert_eq!(oracle.divides(OperandIx::new(0), OperandIx::new(99)), None);
        });
    });
}

#[test]
fn an_enumeration_lists_its_members_up_to_the_bound() {
    // The enum reading is what turns a class into the union of the values it
    // lists, and `MAX_ENUM_MEMBERS` is where it stops: past the bound the
    // relation would become one membership question per member, so the oracle
    // declines and the class stays an instance check.
    Python::attach(|py| {
        let small = built(py, "enum.Enum('Small', {'A': 1, 'B': 2})").unbind();
        let wide = built(py, "enum.Enum('Wide', {f'M{n}': n for n in range(600)})").unbind();
        let plain = built(py, "type('Plain', (), {})").unbind();
        asking(py, Vec::new(), |oracle| {
            let listed = |held: &Py<PyAny>| oracle.enum_members(held.bind(py)).map(|got| got.len());
            assert_eq!(listed(&small), Some(2), "two members, listed");
            assert_eq!(
                listed(&wide),
                None,
                "past MAX_ENUM_MEMBERS the class stays an instance check"
            );
            assert_eq!(listed(&plain), None, "a plain class lists nothing");
        });
    });
}

#[test]
fn an_enumeration_making_an_instance_past_its_members_lists_none() {
    // The union reading stands on the class making no instance but its
    // members: a `_missing_` of its own makes `E(5)`, a metaclass's own
    // `__iter__` hides a member from the list, and a subclass -- made past the
    // class statement, which refuses one -- makes instances of its own, so each
    // is an instance check.
    Python::attach(|py| {
        let program = r"import enum
class Missing(enum.Enum):
    A = 1
    @classmethod
    def _missing_(cls, value):
        pseudo = object.__new__(cls)
        pseudo._name_, pseudo._value_ = f'V{value}', value
        return pseudo
class Hide(enum.EnumMeta):
    def __iter__(cls):
        return (m for m in super().__iter__() if m.name != 'HIDDEN')
class Hidden(enum.Enum, metaclass=Hide):
    A = 1
    HIDDEN = 2
class Valued(enum.Enum):
    A = 1
    def describe(self):
        return self.name
class Derived(enum.Enum):
    A = 1
Below = type.__new__(type(Derived), 'Below', (Derived,), {})
";
        let module = PyModule::from_code(
            py,
            &CString::new(program).expect("no interior nul"),
            c"enum_hooks.py",
            c"enum_hooks",
        )
        .expect("the module compiles");
        asking(py, Vec::new(), |oracle| {
            let listed = |name: &str| {
                oracle
                    .enum_members(&module.getattr(name).expect("the class"))
                    .map(|got| got.len())
            };
            assert_eq!(listed("Missing"), None, "a _missing_ of its own");
            assert_eq!(listed("Hidden"), None, "a metaclass's own __iter__");
            assert_eq!(listed("Valued"), Some(1), "a method beside its members");
            assert_eq!(listed("Derived"), None, "a subclass of its own");
        });
    });
}

#[test]
fn a_class_with_one_instance_and_no_subclass_is_below_its_literal() {
    // `type(...)` and `type(NotImplemented)` refuse a subclass and have one
    // object each, so `leaf_subtype` of either class walks that object: below
    // a table holding it, outside one that does not.
    Python::attach(|py| {
        let values = vec![
            py.Ellipsis(),
            py.NotImplemented(),
            built(py, "type(...)").unbind(),
            built(py, "type(NotImplemented)").unbind(),
        ];
        asking(py, values, |oracle| {
            let class = |slot| Schema::Instance(ClassIx::new(slot));
            let literal = |slot| Schema::Literal(ConstIx::new(slot));
            assert_eq!(oracle.leaf_subtype(&class(2), &literal(0)), Some(true));
            assert_eq!(oracle.leaf_subtype(&class(2), &literal(1)), Some(false));
            assert_eq!(oracle.leaf_subtype(&class(3), &literal(1)), Some(true));
            assert_eq!(oracle.leaf_subtype(&class(3), &literal(0)), Some(false));
        });
    });
}

// THEORY: a-constant-is-the-values-equal-to-it
#[test]
fn none_is_below_a_schema_where_its_value_is() {
    // `leaf_subtype` of `None`'s kind walks its one value: below a table
    // holding `None`, outside one that does not. `bool`'s values are pooled
    // literals the parts reading asks, and any other kind holds values past
    // counting, so neither is asked here.
    Python::attach(|py| {
        let member = built(py, "enum.Enum('One', {'A': 1}).A").unbind();
        let truth = true
            .into_pyobject(py)
            .unwrap()
            .to_owned()
            .into_any()
            .unbind();
        asking(py, vec![member, py.None(), truth], |oracle| {
            let table = |slots: &[usize]| {
                Schema::union(
                    slots
                        .iter()
                        .map(|&slot| Schema::Literal(ConstIx::new(slot))),
                )
            };
            let below = |kind: &Schema, slots: &[usize]| oracle.leaf_subtype(kind, &table(slots));
            assert_eq!(
                below(&Schema::NoneType, &[0]),
                Some(false),
                "None is no member"
            );
            assert_eq!(below(&Schema::NoneType, &[0, 1]), Some(true));
            assert_eq!(below(&Schema::Bool, &[0, 1, 2]), None);
            assert_eq!(below(&Schema::Int, &[0, 1, 2]), None);
        });
    });
}

// THEORY: a-constant-is-the-values-equal-to-it
#[test]
fn the_interpreters_sentinel_compares_by_identity() {
    // `sentinel` (3.15) defines an `__eq__` that answers as identity does, so
    // two of them are two values and one is the value of its literal. A class
    // statement naming itself after it is not the interpreter's type, and
    // neither is a static type of another name.
    Python::attach(|py| {
        let impostor = built(
            py,
            "type('sentinel', (), {'__module__': 'builtins', '__eq__': lambda a, b: True, \
             '__hash__': lambda a: 0})",
        );
        let impostor = impostor.cast::<PyType>().expect("a class");
        assert!(
            !is_the_sentinel_type(impostor).unwrap(),
            "a class statement"
        );
        assert!(!compares_by_identity(impostor).unwrap());
        assert!(
            is_heap_type(impostor).unwrap(),
            "a class statement makes a heap type"
        );
        // A class made where no `__name__` is bound has no `__module__`, and
        // is read as one of its own equality rather than raising.
        let nameless = built(py, "type('Always', (), {'__eq__': lambda a, b: True})");
        let nameless = nameless.cast::<PyType>().expect("a class");
        assert!(nameless.getattr("__module__").is_err(), "no module");
        assert!(!compares_by_identity(nameless).unwrap());
        let integer = py.get_type::<PyInt>();
        assert!(!is_heap_type(&integer).unwrap(), "a builtin is static");
        assert!(
            !is_the_sentinel_type(&integer).unwrap(),
            "another static type"
        );
        let Ok(sentinel) = py.import("builtins").unwrap().getattr("sentinel") else {
            return;
        };
        assert!(compares_by_identity(sentinel.cast::<PyType>().unwrap()).unwrap());
        let made = |name: &str| sentinel.call1((name,)).unwrap().unbind();
        asking(py, vec![made("S"), made("S")], |oracle| {
            let pair = |a, b| oracle.literals_disjoint(ConstIx::new(a), ConstIx::new(b));
            assert_eq!(pair(0, 1), Some(true), "two sentinels of one name");
            assert_eq!(pair(0, 0), Some(false), "one is its literal's value");
        });
    });
}

/// Whether a class compares by identity is read once a query and kept. A class
/// of no `__eq__` of its own answers its two distinct constants apart each time
/// it is asked, one whose `__eq__` is its own declines each time, and the two
/// readings are the two the query holds.
#[test]
fn a_class_is_read_for_its_equality_once_a_query() {
    Python::attach(|py| {
        let plain = built(py, "type('Plain', (), {})");
        let always = built(
            py,
            "type('Always', (), {'__eq__': lambda a, b: True, '__hash__': object.__hash__})",
        );
        let made = |class: &Bound<'_, PyAny>| class.call0().expect("an instance").unbind();
        let pool = vec![made(&plain), made(&plain), made(&always), made(&always)];
        asking(py, pool, |oracle| {
            let pair = |a, b| oracle.literals_disjoint(ConstIx::new(a), ConstIx::new(b));
            for _ in 0..2 {
                assert_eq!(pair(0, 1), Some(true), "two objects of an identity class");
                assert_eq!(pair(2, 3), None, "an equality of the class's own");
            }
            assert_eq!(oracle.identity.borrow().len(), 2, "one reading a class");
        });
    });
}

/// Constants are counted apart in one pass under the equality the pair question trusts:
/// three integers are three, two equal integers held as two objects are one, two objects of
/// a class comparing by identity are two, and an object of a class with an `__eq__` of its
/// own is not counted. `1`, `1.0` and `True` are one, a text and its bytes are two, and
/// `nan`, `None` and a value that does not hash are none.
#[test]
fn constants_are_counted_apart_in_one_pass() {
    Python::attach(|py| {
        let plain = built(py, "type('Plain', (), {})");
        let always = built(
            py,
            "type('Always', (), {'__eq__': lambda a, b: True, '__hash__': object.__hash__})",
        );
        let made = |class: &Bound<'_, PyAny>| class.call0().expect("an instance").unbind();
        let pool = vec![
            built(py, "1").unbind(),
            built(py, "2").unbind(),
            built(py, "3").unbind(),
            built(py, "10 ** 30").unbind(),
            built(py, "10 ** 30").unbind(),
            made(&plain),
            made(&plain),
            made(&always),
            built(py, "1.0").unbind(),
            built(py, "True").unbind(),
            built(py, "'a'").unbind(),
            built(py, "b'a'").unbind(),
            built(py, "float('nan')").unbind(),
            py.None(),
            built(py, "type('NoHash', (), {'__hash__': None})()").unbind(),
        ];
        asking(py, pool, |oracle| {
            for (slots, alone, beside_the_booleans) in [
                (&[][..], 0, 2),
                (&[0, 1, 2], 3, 4),
                (&[3, 4], 1, 3),
                (&[5, 6], 2, 4),
                (&[5, 7], 1, 3),
                (&[0, 8, 9], 1, 2),
                (&[0, 10, 11], 3, 4),
                (&[12, 13, 14], 0, 2),
            ] {
                let constants: Vec<ConstIx> = slots.iter().map(|at| ConstIx::new(*at)).collect();
                let counted = |booleans| oracle.literals_counted_apart(&constants, booleans);
                assert_eq!(counted(false), alone, "{slots:?}");
                assert_eq!(counted(true), beside_the_booleans, "{slots:?} and booleans");
            }
        });
    });
}

#[test]
fn a_fatal_signal_a_probe_raises_is_the_querys_answer() {
    // A probe runs user code, and one interrupted there has answered nothing:
    // the core reads it as a decline, like any probe that raised, and `answer`
    // hands the signal back in place of whatever was decided without it. An
    // ordinary exception is a decline and nothing more, so the verdict stands.
    // Two steps are divided by the operand's own `%`, which runs here; two
    // bounds are compared only where each operand is one the walk reads alike,
    // so a class of the test's own is not asked there. The literal probe runs
    // the walk, whose own slot is the one kept there.
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Order:\n\
              \x20   def __init__(self, raised):\n\
              \x20       self.raised = raised\n\
              \x20   def compared(self, other):\n\
              \x20       raise self.raised\n\
              \x20   __eq__ = __lt__ = __gt__ = __mod__ = __rmod__ = compared\n\
              \x20   __hash__ = object.__hash__\n\
              def interrupted(value):\n\
              \x20   raise KeyboardInterrupt\n",
            c"probes.py",
            c"probes",
        )
        .expect("the module compiles");
        let order = |raised: &str| {
            let raised = py.eval(&CString::new(raised).expect("no nul"), None, None);
            module
                .getattr("Order")
                .and_then(|class| class.call1((raised.expect("the exception evaluates"),)))
                .expect("the operand builds")
                .unbind()
        };
        let one = 1i64.into_pyobject(py).unwrap().into_any().unbind();
        let first = OperandIx::new(0);
        let second = OperandIx::new(1);

        let held = pooled(vec![order("KeyboardInterrupt()"), one.clone_ref(py)]);
        let oracle = PoolRelations::new(py, &held.literals, &held.definitions);
        assert_eq!(oracle.divides(second, first), None, "a decline to the core");
        let raised = oracle
            .answer("decided")
            .expect_err("the signal is the answer");
        assert!(raised.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py));

        let held = pooled(vec![order("ValueError()"), one.clone_ref(py)]);
        let oracle = PoolRelations::new(py, &held.literals, &held.definitions);
        assert_eq!(oracle.divides(second, first), None);
        assert_eq!(
            oracle.answer("decided").expect("a decline alone"),
            "decided"
        );

        let five = 5i64.into_pyobject(py).unwrap().into_any().unbind();
        let predicate = module
            .getattr("interrupted")
            .expect("the predicate")
            .unbind();
        let held = pooled(vec![five, predicate]);
        let oracle = PoolRelations::new(py, &held.literals, &held.definitions);
        let refined = Schema::Refine {
            base: std::sync::Arc::new(Schema::Int),
            constraints: vec![valgebra_core::Constraint::Predicate(
                valgebra_core::PredIx::new(1),
            )]
            .into(),
        };
        // The interrupted predicate ends the walk, which answers nothing, and
        // the kept signal is the query's to raise.
        assert_eq!(
            oracle.leaf_subtype(&Schema::Literal(ConstIx::new(0)), &refined),
            None
        );
        let raised = oracle
            .answer("undecided")
            .expect_err("the signal, not the decline");
        assert!(raised.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py));
    });
}

// THEORY: the-decision-has-three-answers
/// A constant the walk stopped on -- a predicate that raised -- is neither in
/// the set nor out of it: the walk refuses it from the set and from its
/// complement alike, so a bare refusal read as a value outside would refute
/// a literal below `T | ~T`, which holds every value. A part that decides
/// still decides beside a stop: a meet another member refuses is refused, and
/// a union another branch admits is admitted.
#[test]
fn a_constant_the_walk_stopped_on_proves_and_refutes_nothing() {
    Python::attach(|py| {
        let five = 5i64.into_pyobject(py).unwrap().into_any().unbind();
        let raising = built(py, "lambda value: 1 // 0").unbind();
        asking(py, vec![five, raising], |oracle| {
            let literal = Schema::Literal(ConstIx::new(0));
            let stops = Schema::Refine {
                base: std::sync::Arc::new(Schema::Int),
                constraints: vec![valgebra_core::Constraint::Predicate(
                    valgebra_core::PredIx::new(1),
                )]
                .into(),
            };
            let either = Schema::Union(vec![stops.clone(), stops.clone().complement()].into());
            assert_eq!(oracle.leaf_subtype(&literal, &stops), None);
            assert_eq!(
                oracle.leaf_subtype(&literal, &stops.clone().complement()),
                None
            );
            assert_eq!(oracle.leaf_subtype(&literal, &either), None, "T | ~T");
            let beside_str = Schema::Intersection(vec![stops.clone(), Schema::Str].into());
            assert_eq!(oracle.leaf_subtype(&literal, &beside_str), Some(false));
            let or_int = Schema::Union(vec![stops.clone(), Schema::Int].into());
            assert_eq!(oracle.leaf_subtype(&literal, &or_int), Some(true));
            let texts = Schema::Refine {
                base: std::sync::Arc::new(Schema::Str),
                constraints: vec![valgebra_core::Constraint::Predicate(
                    valgebra_core::PredIx::new(1),
                )]
                .into(),
            };
            assert_eq!(oracle.strings_admitted(&texts, &["a"]), None);
            assert_eq!(
                oracle.strings_admitted(&Schema::Str, &["a"]),
                Some(vec![true])
            );
            assert!(
                oracle.fatal.borrow().is_none(),
                "a raised predicate is no signal"
            );
        });
    });
}

#[test]
fn a_pool_slot_out_of_range_declines_rather_than_answering() {
    // Every reader here indexes the pool, and a slot the pool does not hold is
    // a schema and a pool that were not built together. The oracle declines,
    // which the core folds conservatively; answering would be a claim built on
    // a value nobody supplied.
    Python::attach(|py| {
        asking(
            py,
            vec![1i64.into_pyobject(py).unwrap().into_any().unbind()],
            |oracle| {
                assert_eq!(oracle.literal_kind(ConstIx::new(9)), None);
                assert_eq!(
                    oracle.literals_disjoint(ConstIx::new(0), ConstIx::new(9)),
                    None
                );
                assert_eq!(oracle.compare(OperandIx::new(9), OperandIx::new(0)), None);
                assert_eq!(oracle.class_admits_kind(ClassIx::new(9), Kind::Int), None);
            },
        );
    });
}

#[test]
fn a_list_is_not_a_scalar_and_is_read_as_nothing_the_pool_can_order() {
    // The pool holds four kinds of object and a constant is only one of them.
    // A container in a constant slot is not an operand, not a kind, and not
    // ordered -- three declines from one value, which is the shape a schema
    // built against the wrong pool would produce.
    Python::attach(|py| {
        let listed = PyList::new(py, [1i64]).unwrap().into_any().unbind();
        let seven = 7i64.into_pyobject(py).unwrap().into_any().unbind();
        asking(py, vec![listed, seven], |oracle| {
            assert_eq!(oracle.literal_kind(ConstIx::new(0)), None);
            assert_eq!(oracle.constant(ConstIx::new(0)), None);
            assert_eq!(
                oracle.compare(OperandIx::new(0), OperandIx::new(1)),
                None,
                "a list orders against nothing"
            );
        });
    });
}

// THEORY: a-constant-is-the-values-equal-to-it
#[test]
fn a_constant_is_alone_where_equality_joins_nothing_to_it() {
    // `constant_is_alone`: is the constant the only value of its exact type
    // that `==` it. A proof walking the constant through a predicate speaks
    // for the literal only where it is, so the answer is what keeps
    // `Literal[0.0]` from being proved below a sign test `-0.0` fails.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(\
             values=[1, True, 'a', b'x', None, 1.5, 0.0, -0.0, float('nan'),\
                     complex(1, 2), complex(0.0, 2), __import__('decimal').Decimal('1.00'),\
                     enum.Enum('Plain', 'A').A, enum.IntEnum('Number', 'A').A,\
                     type('Always', (), {'__eq__': lambda self, other: True,\
                                         '__hash__': lambda self: 0})(),\
                     object()],\
         )";
        let values: Vec<Py<PyAny>> = built(py, source)
            .getattr("values")
            .unwrap()
            .try_iter()
            .unwrap()
            .map(|value| value.unwrap().unbind())
            .collect();
        asking(py, values, |oracle| {
            let alone = |slot| oracle.constant_is_alone(ConstIx::new(slot));
            for (slot, what) in [
                (0, "an int"),
                (1, "a bool"),
                (2, "a str"),
                (3, "bytes"),
                (4, "None"),
                (5, "a float that is no zero"),
                (8, "nan, which equals nothing"),
                (9, "a complex number with no zero part"),
                (12, "an Enum's member, which compares by identity"),
                (15, "an object of a type comparing by identity"),
            ] {
                assert!(alone(slot), "{what}");
            }
            for (slot, what) in [
                (6, "0.0, which -0.0 equals"),
                (7, "-0.0, which 0.0 equals"),
                (10, "a complex number with a zero part"),
                (11, "a Decimal, which Decimal('1.0') equals"),
                (13, "an IntEnum's member, whose == is int's"),
                (14, "a type whose == is its own"),
            ] {
                assert!(!alone(slot), "{what}");
            }
            assert!(!alone(16), "a slot the pool does not hold");
        });
    });
}

// THEORY: a-constant-is-the-values-equal-to-it
#[test]
fn equal_values_read_alike_where_the_atoms_read_their_equality() {
    // `equal_values_read_alike`: do the values `==` joins to the constant
    // answer a pattern, a length, a bound and a step alike. Those read a
    // builtin's storage, so a builtin subclass with an `__eq__` of its own
    // joins values they tell apart; the standard library's types and identity
    // read alike.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(\
             values=[1, 'a', 1.5, enum.IntEnum('Number', 'A').A,\
                     type('Plain', (str,), {})('a'), __import__('decimal').Decimal('1.00'),\
                     __import__('fractions').Fraction(1, 2), complex(1, 2),\
                     enum.Enum('Color', 'A').A, object(),\
                     type('CI', (str,), {'__eq__': lambda self, other: str.lower(self) == str.lower(other),\
                                        '__hash__': lambda self: hash(str.lower(self))})('a'),\
                     type('ByX', (), {'__eq__': lambda self, other: True,\
                                      '__hash__': lambda self: 0})(),\
                     type('Fraction', (), {'__module__': 'fractions',\
                                         '__eq__': lambda self, other: True,\
                                         '__hash__': lambda self: 0})()],\
         )";
        let values: Vec<Py<PyAny>> = built(py, source)
            .getattr("values")
            .unwrap()
            .try_iter()
            .unwrap()
            .map(|value| value.unwrap().unbind())
            .collect();
        asking(py, values, |oracle| {
            let alike = |slot| oracle.equal_values_read_alike(ConstIx::new(slot));
            for (slot, what) in [
                (0, "an int"),
                (1, "a str"),
                (2, "a float"),
                (3, "an IntEnum's member, whose == is int's"),
                (4, "a str subclass keeping str's =="),
                (5, "a Decimal"),
                (6, "a Fraction"),
                (7, "a complex number"),
                (8, "an Enum's member, which compares by identity"),
                (9, "an object of a type comparing by identity"),
            ] {
                assert!(alike(slot), "{what}");
            }
            assert!(!alike(10), "a str subclass whose == is its own");
            assert!(!alike(11), "a user class whose == is its own");
            assert!(
                !alike(12),
                "a class stating a standard-library module and name"
            );
            assert!(!alike(13), "a slot the pool does not hold");
        });
    });
}

// THEORY: a-constant-is-the-values-equal-to-it
#[test]
fn a_datetime_of_a_changing_clock_joins_two_instants() {
    // 01:30 in the hour New York repeats is one value to `==` and two instants
    // to a bound in another zone, so neither the constant nor the operand there
    // answers for its equal values; every zone of one offset does.
    Python::attach(|py| {
        let values = dated(
            py,
            "[at(2026, 11, 1, 1, 30), at(2026, 11, 1, 1, 30, zone=utc),\
              at(2026, 11, 1, 1, 30, zone=zone(b'ZON0')), dt.time(1, 30, tzinfo=utc),\
              dt.date(2026, 11, 1), dt.timedelta(1),\
              at(2026, 11, 1, 1, 30, zone=new_york),\
              at(2026, 11, 1, 1, 30, zone=Own())]",
        );
        asking(py, values, |oracle| {
            for slot in 0..8 {
                let one_offset = slot < 6;
                let constant = oracle.equal_values_read_alike(ConstIx::new(slot));
                assert_eq!(constant, one_offset, "constant {slot}");
                let operand = oracle.answers_equal_values_alike(OperandIx::new(slot));
                assert_eq!(operand, one_offset, "operand {slot}");
            }
        });
    });
}

// THEORY: a-constant-is-the-values-equal-to-it
#[test]
fn an_operand_answers_equal_values_alike_where_no_method_of_its_own_is_asked() {
    // `x >= b` and `x % b` ask the operand's reflected method, which may tell
    // `0.0` from `-0.0`; a builtin's and a value type's read what `==` reads.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(\
             values=[1.5, 'a', __import__('decimal').Decimal(1), __import__('fractions').Fraction(1),\
                     type('Kept', (float,), {})(1),\
                     type('Step', (float,), {'__rmod__': lambda self, x: 0.0})(1),\
                     type('Bound', (float,), {'__le__': lambda self, x: True})(1),\
                     type('Own', (), {'__le__': lambda self, x: True})()],\
         )";
        let values: Vec<Py<PyAny>> = built(py, source)
            .getattr("values")
            .unwrap()
            .try_iter()
            .unwrap()
            .map(|value| value.unwrap().unbind())
            .collect();
        asking(py, values, |oracle| {
            for (slot, answers, what) in [
                (0, true, "a float"),
                (1, true, "a str"),
                (2, true, "a Decimal"),
                (3, true, "a Fraction"),
                (4, true, "a float subclass keeping its methods"),
                (5, false, "a float subclass dividing by its own rule"),
                (6, false, "a float subclass ordering by its own rule"),
                (7, false, "a class of its own"),
                (8, false, "a slot the pool does not hold"),
            ] {
                let operand = OperandIx::new(slot);
                assert_eq!(
                    oracle.answers_equal_values_alike(operand),
                    answers,
                    "{what}"
                );
            }
        });
    });
}

#[test]
fn a_type_whose_equality_is_its_own_is_not_trusted_to_decide_disjointness() {
    // Two constants are disjoint when they are different values, and "different"
    // is `==`. That is the value's own `==`, so a type that defines one can call
    // two distinct objects equal -- or two equal ones distinct -- and a rule
    // built on its answer would decide a set relation from a user's method.
    //
    // So the question is asked only where the equality is one this oracle can
    // trust: a builtin scalar, whose `==` is Python's, or a type comparing by
    // identity, where two objects are two values by definition. Anything else
    // is declined, and the decline is the whole of the guard -- reading it as
    // "not disjoint" would merge two literals the caller wrote apart.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(\
             always=type('Always', (), {'__eq__': lambda self, other: True, '__hash__': lambda self: 0}),\
             never=type('Never', (), {'__eq__': lambda self, other: False, '__hash__': lambda self: 0}),\
         )";
        let kinds = built(py, source);
        let always = kinds.getattr("always").unwrap();
        let never = kinds.getattr("never").unwrap();
        let values = vec![
            always.call0().unwrap().unbind(),
            always.call0().unwrap().unbind(),
            never.call0().unwrap().unbind(),
            never.call0().unwrap().unbind(),
            1i64.into_pyobject(py).unwrap().into_any().unbind(),
        ];
        asking(py, values, |oracle| {
            let pair = |a, b| oracle.literals_disjoint(ConstIx::new(a), ConstIx::new(b));
            // Two objects of a type that says everything is equal: declined,
            // not answered "not disjoint".
            assert_eq!(pair(0, 1), None, "a type that answers == for itself");
            // And one that says nothing is equal, including itself: declined
            // too, or two constants that are one value would read as two.
            assert_eq!(pair(2, 3), None);
            // A builtin beside it is still answered: the guard is about the
            // type of the values compared, not about the pool holding one.
            assert_eq!(pair(4, 4), Some(false), "1 against itself");

            // The set form applies the same guard per member, so a set holding
            // one untrusted value declines whatever else it holds.
            let ix = |slots: &[usize]| -> Vec<ConstIx> {
                slots.iter().map(|slot| ConstIx::new(*slot)).collect()
            };
            assert_eq!(oracle.literal_sets_disjoint(&ix(&[0]), &ix(&[4])), None);
            assert_eq!(oracle.literal_sets_disjoint(&ix(&[4]), &ix(&[0])), None);
            // Both sides trusted, so the set question is answered.
            assert_eq!(
                oracle.literal_sets_disjoint(&ix(&[4]), &ix(&[4])),
                Some(false)
            );

            // A set holding *both* a shared member and an untrusted one is
            // answered rather than declined, and which side is hashed decides
            // that. The smaller side is hashed and the larger probed, and the
            // probe stops at the first shared member it finds -- so a shared
            // member found before an untrusted one is reached is a proof of
            // non-disjointness, which stands whatever else the set holds.
            //
            // Hashing the larger side instead walks the untrusted value first
            // and declines. Both answers are sound -- a decline is always
            // sound -- so this is precision rather than correctness, and it is
            // pinned because it is the one thing the choice of side decides.
            assert_eq!(
                oracle.literal_sets_disjoint(&ix(&[4, 0]), &ix(&[4])),
                Some(false),
                "a shared member found first is an answer, not a decline"
            );
        });
    });
}

#[test]
fn the_descriptor_reads_an_operand_through_the_same_pool_as_a_constant() {
    // `Constants` has two readers and they answer the same question of two
    // index types: a refinement bound and a literal are both pooled objects,
    // and the descriptor reaches them through this trait rather than touching
    // Python. A reader that declined would leave the lowering with no value.
    Python::attach(|py| {
        let values = vec![
            7i64.into_pyobject(py).unwrap().into_any().unbind(),
            "ab".into_pyobject(py).unwrap().into_any().unbind(),
        ];
        asking(py, values, |oracle| {
            assert_eq!(oracle.operand(OperandIx::new(0)), Some(Operand::Integer(7)));
            assert_eq!(
                oracle.operand(OperandIx::new(1)),
                Some(Operand::Word(b"ab".to_vec(), Kind::Str))
            );
            assert_eq!(oracle.operand(OperandIx::new(9)), None, "past the pool");
            // The two readers agree, which is what makes one pool serve both.
            assert_eq!(
                oracle.operand(OperandIx::new(0)),
                oracle.constant(ConstIx::new(0))
            );
        });
    });
}

#[test]
fn two_builtins_lay_down_layouts_that_conflict() {
    // The layout is what says two classes share no instance: a class deriving
    // from `int` and one deriving from `str` cannot both describe one value,
    // because Python refuses a class body laying down two layouts. A class
    // laying none down carries no layout, and that conflicts with nothing -- so
    // a builtin read as laying none down would stop refuting the pairs it
    // exists to refute.
    //
    // `int` is the first row of the table the layouts are read from, which
    // makes it the one an off-by-one drops. The assertions are the relation
    // rather than the class, because which class names a layout is the
    // oracle's own business and the relation is what the core reads.
    Python::attach(|py| {
        let integer = py.get_type::<PyInt>().into_any().unbind();
        let text = py.get_type::<PyString>().into_any().unbind();
        let from_int = built(py, "type('FromInt', (int,), {})").unbind();
        let plain = built(py, "type('Plain', (), {})").unbind();
        asking(py, vec![integer, text, from_int, plain], |oracle| {
            let class = |slot| oracle.class(ClassIx::new(slot)).expect("the class is read");
            let (integer, text) = (class(0), class(1));
            let (from_int, plain) = (class(2), class(3));
            assert!(
                integer.disjoint_from(&text),
                "an int and a str share no value"
            );
            // A subclass derives from its base, so the two are not disjoint
            // however their layouts compare.
            assert!(!integer.disjoint_from(&from_int));
            assert!(from_int.derives_from(&integer));
            // And a plain class conflicts with nothing: it lays down no layout,
            // and a subclass of it may derive from a builtin as well.
            assert!(!plain.disjoint_from(&integer));
            assert!(!integer.disjoint_from(&plain));
        });
    });
}

#[test]
fn two_classes_whose_slots_add_a_slot_lay_down_layouts_that_conflict() {
    // The same rule for a class over no builtin: `__slots__` that add a slot
    // lay down a layout, and Python refuses a class deriving from two such
    // classes unless one's layout extends the other's. A plain subclass
    // carries its base's layout, a slotted subclass lays down one extending
    // it, and a class deriving from both of those builds -- so the pair is not
    // disjoint however their layouts differ.
    Python::attach(|py| {
        let scope = PyDict::new(py);
        py.run(
            c"class A:\n    __slots__ = ('a',)\nclass B:\n    __slots__ = 'b'\n\
              class C(A):\n    pass\nclass D(A):\n    __slots__ = ('d',)\n\
              class E:\n    __slots__ = ()\n\
              class W:\n    __slots__ = ('__dict__', '__weakref__')\n",
            None,
            Some(&scope),
        )
        .expect("six classes");
        let named = |name: &str| scope.get_item(name).unwrap().unwrap().unbind();
        let classes: Vec<_> = ["A", "B", "C", "D", "E", "W"]
            .into_iter()
            .map(named)
            .collect();
        asking(py, classes, |oracle| {
            let class = |slot| oracle.class(ClassIx::new(slot)).expect("the class is read");
            let (a, b, below, extending) = (class(0), class(1), class(2), class(3));
            let (empty, pointers) = (class(4), class(5));
            assert!(
                a.disjoint_from(&b),
                "two layouts, neither extending the other"
            );
            assert!(b.disjoint_from(&a));
            assert!(
                !below.disjoint_from(&extending),
                "D's layout extends C's, which is A's"
            );
            assert!(!extending.disjoint_from(&below));
            assert!(!a.disjoint_from(&extending), "a base and what extends it");
            assert!(below.disjoint_from(&b) && extending.disjoint_from(&b));
            // Slots that add no slot lay down nothing.
            assert!(!empty.disjoint_from(&a) && !pointers.disjoint_from(&a));
            assert!(!empty.lays_down_a_layout() && !pointers.lays_down_a_layout());
            // And a slotted class over no builtin holds values of no kind, where
            // a plain one declines, but for `bool`, which takes no subclass.
            for kind in Kind::ALL {
                assert_eq!(oracle.class_admits_kind(ClassIx::new(0), kind), Some(false));
                let plain = (kind == Kind::Bool).then_some(false);
                assert_eq!(oracle.class_admits_kind(ClassIx::new(4), kind), plain);
            }
        });
    });
}

/// A bound of an order, by its operand.
type OrderBound = fn(OperandIx) -> Constraint;

// THEORY: a-refinement-narrows-its-base
#[test]
fn a_bound_gives_a_value_of_a_class_where_one_is_next_to_it() {
    // The operand where its bound is closed, and the value next to it where it is
    // strict: a resolution further, an infinity, or the `Decimal` of a number.
    Python::attach(|py| {
        let (date, span) = (
            "__import__('datetime').date",
            "__import__('datetime').timedelta",
        );
        let moment = "__import__('datetime').datetime";
        let decimal = "__import__('decimal').Decimal";
        let asks = |class: &str, bounds: &[(OrderBound, &str)], other: Option<Schema>| {
            let mut pool = vec![built(py, class).unbind()];
            let mut constraints = Vec::new();
            for (bound, operand) in bounds {
                constraints.push(bound(OperandIx::new(pool.len())));
                pool.push(built(py, operand).unbind());
            }
            let refined = Schema::refine(Schema::Instance(ClassIx::new(0)), constraints);
            asking(py, pool, |oracle| {
                oracle.holds_a_value_of_its_bounds(&refined, other.as_ref())
            })
        };
        let (day, next) = (format!("{date}(2020, 1, 1)"), format!("{date}(2020, 1, 2)"));
        let [ge, gt, le, lt]: [OrderBound; 4] = [
            Constraint::Ge,
            Constraint::Gt,
            Constraint::Le,
            Constraint::Lt,
        ];
        let zero = format!("{decimal}(0)");
        for (class, bounds, held) in [
            (date, vec![(ge, day.as_str())], true),
            (date, vec![(le, &day)], true),
            (date, vec![(gt, &day)], true),
            (date, vec![(lt, &day)], true),
            (date, vec![(gt, &day), (lt, &next)], false),
            (date, vec![(ge, &next), (le, &day)], false),
            (date, vec![(gt, &format!("{date}.max"))], false),
            (date, vec![(lt, &format!("{date}.min"))], false),
            (moment, vec![(gt, &format!("{moment}(2020, 1, 1)"))], true),
            (span, vec![(gt, &format!("{span}(0)"))], true),
            (span, vec![(lt, &format!("{span}(0)"))], true),
            (decimal, vec![(gt, &zero)], true),
            (decimal, vec![(lt, &zero)], true),
            (decimal, vec![(ge, "0"), (le, "100")], true),
            (decimal, vec![(gt, "0"), (lt, "1")], false),
            (decimal, vec![(ge, "2**70"), (le, "2**71")], false),
            (date, vec![(ge, "0")], false),
        ] {
            assert_eq!(asks(class, &bounds, None), held, "{class} {}", bounds[0].1);
            assert_eq!(
                asks(class, &bounds, Some(Schema::Str)),
                held,
                "{class} outside str"
            );
            let own = Schema::Instance(ClassIx::new(0));
            assert!(!asks(class, &bounds, Some(own)), "{class} outside itself");
        }
        assert!(!asks(date, &[(Constraint::MultipleOf, &day)], None));
    });
}

#[test]
fn a_class_adds_the_slots_python_laid_down_for_it() {
    // What tells a layout where the size does not: a member Python made for a
    // name of the class's own `__slots__`, a private one under its mangled name.
    // Naming `__slots__` afterwards lays nothing down, nor do the two pointers.
    Python::attach(|py| {
        let scope = PyDict::new(py);
        py.run(
            c"class A:\n    __slots__ = ('a',)\nclass One:\n    __slots__ = 'one'\n\
              class Private:\n    __slots__ = ('__x',)\n\
              class _Owned:\n    __slots__ = ['__y']\n\
              class Mixed:\n    __slots__ = ('__dict__', 'm')\n\
              class Below(A):\n    pass\nclass Empty:\n    __slots__ = ()\n\
              class Pointers:\n    __slots__ = ('__dict__', '__weakref__')\n\
              class Late:\n    pass\nLate.__slots__ = ('late',)\n\
              class Lent:\n    pass\nLent.__slots__ = ('a',)\nLent.a = A.__dict__['a']\n",
            None,
            Some(&scope),
        )
        .expect("ten classes");
        let adds = |name: &str| {
            let class = scope.get_item(name).unwrap().unwrap();
            adds_slots(class.cast::<PyType>().unwrap()).unwrap()
        };
        for name in ["A", "One", "Private", "_Owned", "Mixed"] {
            assert!(adds(name), "{name} adds a slot");
        }
        for name in ["Below", "Empty", "Pointers", "Late", "Lent"] {
            assert!(!adds(name), "{name} adds none");
        }
    });
}

#[test]
#[cfg(all(Py_3_12, not(PyPy)))]
fn a_class_made_at_run_time_lays_down_the_layout_its_size_says() {
    // `deque` and `array` are C types made at run time, which list no slots, and
    // a slot of a Python class is a pointer more of its size.
    Python::attach(|py| {
        let classes: Vec<_> = [
            "__import__('collections').deque",
            "__import__('array').array",
            "type('Below', (__import__('collections').deque,), {})",
            "type('Plain', (), {})",
            "type('Slotted', (), {'__slots__': ('x',)})",
        ]
        .into_iter()
        .map(|source| built(py, source).unbind())
        .collect();
        asking(py, classes, |oracle| {
            let class = |slot| oracle.class(ClassIx::new(slot)).expect("the class is read");
            let (deque, array, below) = (class(0), class(1), class(2));
            assert!(deque.disjoint_from(&array) && array.disjoint_from(&below));
            assert!(!deque.disjoint_from(&below), "a subclass extends it");
            assert!(!class(3).lays_down_a_layout() && !class(3).disjoint_from(&deque));
            assert!(class(4).disjoint_from(&deque));
            assert_eq!(
                oracle.class_admits_kind(ClassIx::new(0), Kind::List),
                Some(false)
            );
        });
    });
}

#[test]
#[cfg(not(PyPy))]
fn a_type_defined_in_c_lays_down_the_layout_its_size_says() {
    // A static type lays down a layout of its own where its instance is larger
    // than its base's. `complex` holds two floats over `object`, so it conflicts
    // with `int` and holds values of no kind. `Exception` holds what
    // `BaseException` lays down and nothing more, so `ValueError` and
    // `TypeError` carry one layout and a class deriving from both builds, and
    // `OSError` adds fields over it, which extends it. A slot lays one down, and
    // `object`, which derives from nothing, lays down nothing.
    Python::attach(|py| {
        let classes: Vec<_> = [
            "complex",
            "int",
            "ValueError",
            "TypeError",
            "OSError",
            "type('Plain', (), {})",
            "type('Slotted', (), {'__slots__': ('x',)})",
            "object",
        ]
        .into_iter()
        .map(|source| built(py, source).unbind())
        .collect();
        asking(py, classes, |oracle| {
            let class = |slot| oracle.class(ClassIx::new(slot)).expect("the class is read");
            let (complex, integer, value, kind) = (class(0), class(1), class(2), class(3));
            let (os, plain, slotted, object) = (class(4), class(5), class(6), class(7));
            assert!(
                complex.disjoint_from(&integer),
                "complex lays down a layout"
            );
            assert!(complex.disjoint_from(&value) && complex.disjoint_from(&slotted));
            assert!(
                !value.disjoint_from(&kind),
                "ValueError and TypeError carry BaseException's layout"
            );
            assert!(!os.disjoint_from(&value), "OSError's layout extends it");
            assert!(os.disjoint_from(&integer));
            assert!(!plain.lays_down_a_layout() && !object.lays_down_a_layout());
            assert!(slotted.disjoint_from(&integer));
            for kind in Kind::ALL {
                assert_eq!(oracle.class_admits_kind(ClassIx::new(0), kind), Some(false));
            }
        });
    });
}

#[test]
fn a_class_relation_needs_both_sides_to_denote_a_set() {
    // `leaf_subtype` reads the class order for a pair of `Instance` atoms, and
    // the order answers for a class only where `isinstance` is a property of a
    // value's type. A metaclass that computes either check breaks that on its
    // own side alone: a hooked *superclass* holds whatever its code says, and a
    // hooked *subject* is a set no snapshot of the order describes. So the
    // decline is either side, not both -- reading it as both lets one hooked
    // class through whichever position it takes.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(\
             plain=type('Plain', (), {}),\
             also=type('Also', (), {}),\
             instance_hook=type('MetaI', (type,), {'__instancecheck__': lambda self, other: True})('HookedI', (), {}),\
             subclass_hook=type('MetaS', (type,), {'__subclasscheck__': lambda self, other: True})('HookedS', (), {}),\
         )";
        let built = built(py, source);
        let slots: Vec<Py<PyAny>> = ["plain", "also", "instance_hook", "subclass_hook"]
            .iter()
            .map(|name| built.getattr(*name).unwrap().unbind())
            .collect();
        asking(py, slots, |oracle| {
            let relate = |sub: usize, sup: usize| {
                oracle.leaf_subtype(
                    &Schema::Instance(ClassIx::new(sub)),
                    &Schema::Instance(ClassIx::new(sup)),
                )
            };
            assert_eq!(
                relate(0, 1),
                Some(false),
                "two ordinary classes are read from the order"
            );
            assert_eq!(relate(0, 0), Some(true), "a class is below itself");
            for hooked in [2, 3] {
                assert_eq!(
                    relate(0, hooked),
                    None,
                    "a hooked supertype is a set the order does not describe"
                );
                assert_eq!(relate(hooked, 0), None, "and so is a hooked subject");
            }
        });
    });
}

#[test]
fn a_class_says_what_a_direct_instance_can_carry() {
    // What a direct instance can hold under a name is read off the namespaces
    // of the class's `__mro__`, as a lookup on the instance reads them: a name
    // nothing defines is free where the instance has a `__dict__`, a slot is
    // free, a plain definition gives way to the instance's dictionary, and a
    // property, a value fixed on a class without a dictionary, a
    // `__getattribute__` hook, or a `__getattr__` hook with nothing else to
    // hold the name answers with code. Beside a `__getattr__` hook a slot or a
    // dictionary holds any value and is never missing, since the hook answers
    // where either holds nothing. `object`'s namespace is read too, so its
    // `__class__` is a data descriptor and its `__init__` a plain definition.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(\
             plain=type('Plain', (), {}),\
             body=type('Body', (), {'x': 5}),\
             below=type('Below', (type('Above', (), {'x': property(lambda self: 5)}),), {'x': 5}),\
             prop=type('Prop', (), {'x': property(lambda self: 5)}),\
             slotted=type('Slotted', (), {'__slots__': ('x',)}),\
             closed=type('Closed', (), {'__slots__': ('y',)}),\
             fixed=type('Fixed', (), {'__slots__': (), 'x': 5}),\
             served=type('Served', (), {'__slots__': (), '__getattr__': lambda self, name: 1}),\
             guarded=type('Guarded', (), {'__getattribute__': lambda self, name: 1}),\
             single=type('Single', (), {'__slots__': 'x'}),\
             setter=type('Setter', (), {'x': type('SetOnly', (), {'__get__': lambda self, obj, owner=None: 1, '__set__': lambda self, obj, value: None})()}),\
             deleter=type('Deleter', (), {'x': type('DeleteOnly', (), {'__get__': lambda self, obj, owner=None: 1, '__delete__': lambda self, obj: None})()}),\
             counted=type('Counted', (int,), {'x': 0}),\
             failure=type('Failure', (Exception,), {'x': 0}),\
             hooked=type('MetaI', (type,), {'__instancecheck__': lambda self, other: True})('HookedI', (), {}),\
             unset=type('Unset', (), {'__slots__': ('x',), '__getattr__': lambda self, name: 1}),\
             lacking=type('Lacking', (), {'__getattr__': lambda self, name: 1}),\
         )";
        let built = built(py, source);
        let names = [
            "plain", "body", "below", "prop", "slotted", "closed", "fixed", "served", "guarded",
            "single", "setter", "deleter", "counted", "failure", "hooked", "unset", "lacking",
        ];
        let slots: Vec<Py<PyAny>> = names
            .iter()
            .map(|name| built.getattr(*name).unwrap().unbind())
            .collect();
        asking(py, slots, |oracle| {
            let reach = |slot: usize, name: &str| oracle.attribute_reach(ClassIx::new(slot), name);
            let expected = [
                Reach::Anything,
                Reach::AnyValue,
                Reach::AnyValue,
                Reach::Unread,
                Reach::Anything,
                Reach::Missing,
                Reach::Unread,
                Reach::Unread,
                Reach::Unread,
                // A slot `__slots__` names as one string, and a descriptor
                // defining either half of what makes one a data descriptor.
                Reach::Anything,
                Reach::Unread,
                Reach::Unread,
                // An `int` subclass and an exception: their bases define the
                // generic lookup on some releases, which is no hook on any.
                Reach::AnyValue,
                Reach::AnyValue,
            ];
            for (slot, want) in expected.into_iter().enumerate() {
                assert_eq!(reach(slot, "x"), Some(want), "{}", names[slot]);
                // The snapshot the descriptor reads carries the same reading.
                let snapshot = oracle.class(ClassIx::new(slot)).expect("a pure class");
                assert_eq!(snapshot.reach("x"), want, "{}'s snapshot", names[slot]);
            }
            assert_eq!(reach(5, "y"), Some(Reach::Anything), "a slot of its own");
            assert_eq!(reach(0, "__class__"), Some(Reach::Unread));
            assert_eq!(reach(0, "__init__"), Some(Reach::AnyValue));
            // A class whose `isinstance` runs code is not one this reads.
            assert_eq!(reach(14, "x"), None);
            for (slot, holder) in [(15, "an unset slot"), (16, "a dictionary")] {
                assert_eq!(
                    reach(slot, "x"),
                    Some(Reach::AnyValue),
                    "{holder} beside a hook"
                );
                let snapshot = oracle.class(ClassIx::new(slot)).expect("a pure class");
                assert_eq!(snapshot.reach("x"), Reach::AnyValue, "{holder}'s snapshot");
            }
        });
    });
}

#[test]
fn a_class_assigned_to_between_two_queries_is_read_again() {
    // Only the namespaces no assignment reaches are read once for the process.
    // A class's own is read once per query, so a property assigned to it
    // between two queries is what the second one reads, and taking it away
    // again is too.
    Python::attach(|py| {
        let class = built(py, "type('Point', (), {'x': 0})");
        let reach = || {
            asking(py, vec![class.clone().unbind()], |oracle| {
                oracle.attribute_reach(ClassIx::new(0), "x")
            })
        };
        assert_eq!(reach(), Some(Reach::AnyValue));
        class
            .setattr("x", built(py, "property(lambda self: 0)"))
            .expect("a plain class takes an attribute");
        assert_eq!(reach(), Some(Reach::Unread));
        class.delattr("x").expect("the attribute is there");
        assert_eq!(reach(), Some(Reach::Anything));
    });
}

#[test]
fn a_record_a_class_cannot_carry_is_not_refuted_against_a_kind() {
    // A class met with a record refutes against a kind on one value: a direct
    // instance carrying the record, which is a plain object and no string. A
    // class laid out with no dictionary and no slot for the field has no such
    // instance, so the same pair is declined by both deciders rather than
    // refuted on a value that does not exist.
    Python::attach(|py| {
        let source = "types.SimpleNamespace(\
             plain=type('Plain', (), {}),\
             closed=type('Closed', (), {'__slots__': ('y',)}),\
         )";
        let built = built(py, source);
        let slots: Vec<Py<PyAny>> = ["plain", "closed"]
            .iter()
            .map(|name| built.getattr(*name).unwrap().unbind())
            .collect();
        asking(py, slots, |oracle| {
            let met = |class: usize| {
                Schema::meet([
                    Schema::Instance(ClassIx::new(class)),
                    Schema::attr_record(vec![valgebra_core::Attribute {
                        name: "x".into(),
                        schema: Schema::Int,
                    }]),
                ])
            };
            assert_eq!(
                met(0).subtype_relation_under(&Schema::Str, oracle, &[]),
                valgebra_core::Relation::Fails
            );
            assert_eq!(
                met(1).subtype_relation_under(&Schema::Str, oracle, &[]),
                valgebra_core::Relation::Unknown
            );
        });
    });
}

/// A class is read through code of its own -- the `__slots__` it names, by
/// iterating them, and a descriptor's type, whose `__set__` a data-descriptor
/// test looks up -- and a signal either raises is the relation's to raise: the
/// oracle declines the question, and the query's answer is the signal.
///
/// A metaclass answering `__dict__` or `__eq__` is no such code: Python reads a
/// class's namespace and dispatches `==` through what the class laid down, and
/// asks no `__getattribute__` for either (the language reference, "Special
/// method lookup"). Neither hook runs, so neither class is read through it --
/// the namespace is the one the class statement filled, and two instances of a
/// class whose metaclass hides its `__eq__` behind `object`'s compare by
/// identity, as `==` on them does.
#[test]
fn a_signal_reading_a_class_is_the_answer() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Loud(dict):\n\
              \x20   def __contains__(self, key):\n\
              \x20       raise KeyboardInterrupt\n\
              class Namespace(type):\n\
              \x20   def __getattribute__(cls, name):\n\
              \x20       if name == '__dict__':\n\
              \x20           return Loud(type.__getattribute__(cls, '__dict__'))\n\
              \x20       return type.__getattribute__(cls, name)\n\
              class Unread(metaclass=Namespace):\n\
              \x20   pass\n\
              class Names:\n\
              \x20   read = False\n\
              \x20   def __iter__(self):\n\
              \x20       if Names.read:\n\
              \x20           raise KeyboardInterrupt\n\
              \x20       Names.read = True\n\
              \x20       return iter(['x'])\n\
              class Slotted:\n\
              \x20   __slots__ = Names()\n\
              class Stopping:\n\
              \x20   def __get__(self, obj, cls):\n\
              \x20       raise KeyboardInterrupt\n\
              class Descriptor:\n\
              \x20   __set__ = Stopping()\n\
              class Holder:\n\
              \x20   x = Descriptor()\n\
              class Equality(type):\n\
              \x20   def __getattribute__(cls, name):\n\
              \x20       if name == '__eq__':\n\
              \x20           raise KeyboardInterrupt\n\
              \x20       return type.__getattribute__(cls, name)\n\
              class Opaque(metaclass=Equality):\n\
              \x20   def __eq__(self, other):\n\
              \x20       return True\n\
              \x20   __hash__ = object.__hash__\n\
              class Hidden(metaclass=Equality):\n\
              \x20   pass\n\
              first, second = Opaque(), Opaque()\n\
              one, two = Hidden(), Hidden()\n",
            c"class_reads.py",
            c"class_reads",
        )
        .expect("the module compiles");
        let slot = |name: &str| module.getattr(name).expect("the name").unbind();
        let interrupted = |oracle: PoolRelations<'_, '_>| {
            let raised = oracle.answer(()).expect_err("the signal is the answer");
            assert!(raised.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py));
        };
        let quiet = |oracle: PoolRelations<'_, '_>| {
            oracle.answer(()).expect("no hook ran");
        };
        let held = pooled(vec![slot("Slotted")]);
        let oracle = PoolRelations::new(py, &held.literals, &held.definitions);
        // A size says the layout from 3.12 on, and no name of a slot is read.
        let of_an_int = oracle.direct_instance_of_kind(ClassIx::new(0), Kind::Int);
        if cfg!(all(Py_3_12, not(PyPy))) {
            assert_eq!(of_an_int, Some(false));
            quiet(oracle);
        } else {
            assert_eq!(of_an_int, None);
            interrupted(oracle);
        }
        let held = pooled(vec![slot("Holder")]);
        let oracle = PoolRelations::new(py, &held.literals, &held.definitions);
        assert_eq!(oracle.attribute_reach(ClassIx::new(0), "x"), None);
        interrupted(oracle);
        let held = pooled(vec![slot("Unread")]);
        let oracle = PoolRelations::new(py, &held.literals, &held.definitions);
        assert_eq!(
            oracle.direct_instance_of_kind(ClassIx::new(0), Kind::Int),
            Some(false),
            "Unread is read through the namespace its class statement filled"
        );
        quiet(oracle);
        // Opaque's own `__eq__` answers `True`, which the metaclass hides;
        // Hidden's is `object`'s, which it hides too.
        let held = pooled(vec![
            slot("first"),
            slot("second"),
            slot("one"),
            slot("two"),
        ]);
        let oracle = PoolRelations::new(py, &held.literals, &held.definitions);
        assert_eq!(
            oracle.literals_disjoint(ConstIx::new(0), ConstIx::new(1)),
            None,
            "an equality of its own"
        );
        assert_eq!(
            oracle.literals_disjoint(ConstIx::new(2), ConstIx::new(3)),
            Some(true),
            "identity, as `==` on them is"
        );
        quiet(oracle);
    });
}

/// A module built under `name` whose import the import system recorded at
/// `origin`, `None` for no origin.
fn module_from<'py>(py: Python<'py>, name: &str, origin: Option<&str>) -> Bound<'py, PyAny> {
    let module = pyo3::types::PyModule::new(py, name).expect("a module object");
    let options = PyDict::new(py);
    options.set_item("origin", origin).expect("a dict holds it");
    let spec = py
        .import("importlib.machinery")
        .and_then(|machinery| machinery.getattr("ModuleSpec"))
        .and_then(|spec| spec.call((name, py.None()), Some(&options)))
        .expect("a module spec");
    module
        .setattr("__spec__", spec)
        .expect("a module takes a spec");
    module.into_any()
}

/// The archive's name holds the version's digits, and the `t` of a free-threaded
/// build on every platform but Windows, as `getpath.py` writes it.
#[test]
fn the_interpreters_archive_is_named_for_its_version_and_its_threads() {
    for (free_threaded, windows, name) in [
        (false, false, "python315.zip"),
        (true, false, "python315t.zip"),
        (false, true, "python315.zip"),
        (true, true, "python315.zip"),
    ] {
        assert_eq!(archive_named((3, 15), free_threaded, windows), name);
    }
}

// THEORY: a-constant-is-the-values-equal-to-it
/// The standard library's module is the one the interpreter ships: loaded
/// from the directory `sysconfig` names for it or from the archive the
/// interpreter's path names beside it, or frozen or built in. One loaded from
/// elsewhere under its name is the program's own, be it from an archive of another
/// name or in another directory. One with no origin is placed nowhere, and a module
/// replaced under a name is read again rather than answered from the one before it.
#[test]
fn the_standard_library_is_the_module_the_interpreter_ships() {
    Python::attach(|py| {
        let ships = |module: &Bound<'_, PyAny>| {
            ships_with_the_interpreter(&PyString::intern(py, "fractions"), module)
                .expect("a module is placed")
        };
        let shipped = py
            .import("fractions")
            .expect("fractions imports")
            .into_any();
        assert!(ships(&shipped), "the module the interpreter loaded");
        let elsewhere = module_from(py, "fractions", Some("/nowhere/fractions.py"));
        assert!(!ships(&elsewhere), "a program's own, under the name");
        assert!(ships(&shipped), "the shipped module, read again");
        let stdlib: String = py
            .import("sysconfig")
            .and_then(|sysconfig| sysconfig.call_method1("get_path", ("stdlib",)))
            .and_then(|path| path.extract())
            .expect("the standard library's directory");
        let inside = format!("{stdlib}/fractions.py");
        assert!(ships(&module_from(py, "fractions", Some(&inside))));
        // The default path names the archive whether or not the interpreter ships one.
        let path: Vec<String> = py
            .import("sys")
            .and_then(|sys| sys.getattr("path"))
            .and_then(|path| path.extract())
            .expect("the path is a list of strings");
        let archive = path
            .iter()
            .find(|entry| entry.ends_with(&the_interpreters_archive(py)))
            .expect("the default path names an archive");
        let zipped = format!("{archive}/fractions.pyc");
        assert!(ships(&module_from(py, "fractions", Some(&zipped))));
        let beside = archive.replace(".zip", "_own.zip");
        for own in [
            format!("{beside}/fractions.py"),
            format!("/nowhere/{}/fractions.py", the_interpreters_archive(py)),
        ] {
            assert!(!ships(&module_from(py, "fractions", Some(&own))), "{own}");
        }
        assert!(ships(&module_from(py, "fractions", Some("frozen"))));
        assert!(ships(&module_from(py, "fractions", Some("built-in"))));
        assert!(!ships(&module_from(py, "fractions", None)), "no origin");
        let unplaced = pyo3::types::PyModule::new(py, "fractions").expect("a module object");
        assert!(!ships(unplaced.as_any()), "no spec");
    });
}

rusty_fork_test! {
    /// A class a module of the program's own binds under a standard-library
    /// name is neither an exact rational nor a value type, and the shipped
    /// class is neither while the name binds the other module: the class is
    /// asked by identity with what the interpreter's module binds. Run in a
    /// process of its own, since `sys.modules` is swapped.
    #[test]
    fn a_class_a_shadowing_module_binds_is_no_value_type() {
        Python::attach(|py| {
            let modules = py
                .import("sys")
                .and_then(|sys| sys.getattr("modules"))
                .expect("sys.modules");
            let shipped = py.import("fractions").expect("fractions imports");
            let fraction = shipped.getattr("Fraction").expect("Fraction");
            let fraction = fraction.cast::<PyType>().expect("a class");
            let shadow = module_from(py, "fractions", Some("/nowhere/fractions.py"));
            py.run(
                c"class Fraction:\n    pass\n",
                Some(&shadow.getattr("__dict__").unwrap().cast_into::<PyDict>().unwrap()),
                None,
            )
            .expect("the shadow's class");
            let own = shadow.getattr("Fraction").unwrap();
            let own = own.cast::<PyType>().unwrap();
            modules.set_item("fractions", &shadow).unwrap();
            assert!(!is_exact_rational(own).unwrap());
            assert_eq!(value_type(own).unwrap(), None);
            assert!(!is_exact_rational(fraction).unwrap(), "the name binds the shadow");
            modules.set_item("fractions", &shipped).unwrap();
            assert!(is_exact_rational(fraction).unwrap());
            assert_eq!(value_type(fraction).unwrap(), Some(Line::One));
        });
    }
}

rusty_fork_test! {
    /// The namespace readings kept across queries stop at
    /// `MAX_KEPT_NAMESPACES` classes: one past it empties the table and keeps
    /// the class that crossed it, which a reading of it then finds. Run in a
    /// process of its own, since the table is the process's.
    #[test]
    fn the_kept_namespaces_stop_at_their_bound() {
        Python::attach(|py| {
            let make = py.get_type::<PyType>();
            let class = |at: usize| {
                let namespace = PyDict::new(py);
                namespace.set_item("a", at).expect("a namespace");
                make.call1((format!("Kept{at}"), PyTuple::empty(py), namespace))
                    .expect("a class")
            };
            let held = || {
                KEPT_NAMESPACES
                    .get(py)
                    .map_or(0, |table| table.lock().expect("not poisoned").len())
            };
            let mut classes = Vec::new();
            for at in 0..=MAX_KEPT_NAMESPACES {
                if at == MAX_KEPT_NAMESPACES {
                    assert_eq!(held(), MAX_KEPT_NAMESPACES, "each class kept up to the bound");
                }
                let read = class(at);
                read_namespace(&read, false, &mut Vec::new()).expect("a namespace reads");
                classes.push(read);
            }
            assert_eq!(held(), 1);
            let (first, last) = (&classes[0], &classes[MAX_KEPT_NAMESPACES]);
            assert!(KeptNamespace::of(first).is_none());
            assert!(KeptNamespace::of(last).is_some());
            let mut descriptors = Vec::new();
            let kept = KeptNamespace::of(last).expect("kept");
            assert!(
                kept.holds(&namespace_by_type(last).expect("read"), last, &mut descriptors)
                    .expect("read"),
                "the namespace it was read from holds"
            );
            last.setattr("b", 1).expect("an assignment");
            assert!(
                !kept
                    .holds(&namespace_by_type(last).expect("read"), last, &mut descriptors)
                    .expect("read"),
                "a namespace missing a name is not the one kept"
            );
        });
    }
}

rusty_fork_test! {
    /// A namespace is kept where every name is an exact `str` and its
    /// `__slots__`, if any, is an exact `str` or tuple of them, and never for a
    /// generic namespace; a name no slot names, of a builtin value type, is
    /// marked by its type. Read off the table, since a relation answers alike
    /// with the reading kept or read again. A name of a `str` subclass is
    /// written into the class's dict itself: `setattr` makes a name an exact
    /// `str`, and so does `type()` from `CPython` 3.16.
    #[test]
    fn a_namespace_is_kept_where_its_reading_runs_no_code() {
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c"class Plain:\n    alpha = 1\n    def f(self):\n        pass\n\
                  class Slotted:\n    __slots__ = ('x',)\n\
                  class Listed:\n    __slots__ = ['x']\n\
                  class Odd(str):\n    pass\n\
                  class Keyed:\n    pass\n\
                  import gc\n\
                  gc.get_referents(Keyed.__dict__)[0][Odd('odd')] = 1\n\
                  class Fresh:\n    pass\n",
                c"kept.py",
                c"kept",
            )
            .expect("the classes");
            let class = |name: &str| module.getattr(name).expect("a class");
            let read = |class: &Bound<'_, PyAny>, generic: bool| {
                read_namespace(class, generic, &mut Vec::new()).expect("a namespace reads");
            };
            let flag = |class: &Bound<'_, PyAny>, name: &str| {
                KeptNamespace::of(class)
                    .expect("kept")
                    .members
                    .iter()
                    .find(|(kept, _, _)| kept.bind(py).to_str().is_ok_and(|kept| kept == name))
                    .expect("the name")
                    .2
            };
            let plain = class("Plain");
            read(&plain, false);
            assert!(flag(&plain, "alpha").is_some() && flag(&plain, "f").is_some());
            let slotted = class("Slotted");
            read(&slotted, false);
            assert_eq!(flag(&slotted, "x"), None, "a slot is read off its descriptor");
            assert_eq!(flag(&slotted, "__slots__"), None);
            assert!(flag(&slotted, "__module__").is_some());
            for unkept in ["Listed", "Keyed"] {
                read(&class(unkept), false);
                assert!(KeptNamespace::of(&class(unkept)).is_none(), "{unkept}");
            }
            read(&class("Fresh"), true);
            assert!(KeptNamespace::of(&class("Fresh")).is_none(), "a generic namespace");
        });
    }

    /// A kept reading holds a namespace with the same names in their order,
    /// each read as the same member, and no other: a name at another address
    /// with the same text holds, and another text, a value of another type, a
    /// name deleted, another class's slot descriptor and other slot names do
    /// not.
    #[test]
    fn a_kept_reading_holds_only_its_own_names_and_members() {
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c"class Plain:\n    alpha = 1\n    def f(self):\n        pass\n\
                  class Slotted:\n    __slots__ = ('x',)\n\
                  class Other:\n    __slots__ = ('x',)\n",
                c"held.py",
                c"held",
            )
            .expect("the classes");
            let class = |name: &str| module.getattr(name).expect("a class");
            let holds = |kept: &KeptNamespace, class: &Bound<'_, PyAny>| {
                kept.holds(&namespace_by_type(class).expect("read"), class, &mut Vec::new())
                    .expect("read")
            };
            let plain = class("Plain");
            read_namespace(&plain, false, &mut Vec::new()).expect("a namespace reads");
            let kept = KeptNamespace::of(&plain).expect("kept");
            assert!(holds(&kept, &plain), "the namespace it was read from");
            let respelled = |text: &str| KeptNamespace {
                members: kept
                    .members
                    .iter()
                    .map(|(name, member, builtin)| {
                        let named = name.bind(py).to_str().is_ok_and(|name| name == "alpha");
                        let name = if named {
                            PyString::new(py, text).unbind()
                        } else {
                            name.clone_ref(py)
                        };
                        (name, *member, *builtin)
                    })
                    .collect(),
                slots_at: kept.slots_at,
                slots: kept.slots.clone(),
                reading: kept.reading.clone(),
            };
            assert!(holds(&respelled("alpha"), &plain), "the same text elsewhere");
            assert!(!holds(&respelled("omega"), &plain), "another text");
            plain.setattr("alpha", "a").expect("an assignment");
            assert!(!holds(&kept, &plain), "a value of another type");
            plain.setattr("alpha", 2).expect("an assignment");
            assert!(holds(&kept, &plain), "a value of the same builtin type");
            plain.setattr("omega", 1).expect("an assignment");
            read_namespace(&plain, false, &mut Vec::new()).expect("a namespace reads");
            let grown = KeptNamespace::of(&plain).expect("kept");
            plain.delattr("omega").expect("a deletion");
            assert!(!holds(&grown, &plain), "the last name deleted");
            let slotted = class("Slotted");
            read_namespace(&slotted, false, &mut Vec::new()).expect("a namespace reads");
            let kept = KeptNamespace::of(&slotted).expect("kept");
            assert!(holds(&kept, &slotted), "the slots it was read with");
            let foreign = namespace_by_type(&class("Other"))
                .and_then(|namespace| namespace.get_item("x"))
                .expect("Other's slot");
            slotted.setattr("x", &foreign).expect("an assignment");
            assert!(!holds(&kept, &slotted), "another class's slot descriptor");
            let renamed = PyTuple::new(py, ["y"]).expect("a tuple");
            let slotted = class("Slotted");
            read_namespace(&slotted, false, &mut Vec::new()).expect("a namespace reads");
            let kept = KeptNamespace::of(&slotted).expect("kept");
            slotted.setattr("__slots__", renamed).expect("an assignment");
            assert!(!holds(&kept, &slotted), "other slot names");
        });
    }
}

/// Slots read without running code are an exact `str` or an exact tuple of
/// exact strings, and nothing else.
#[test]
fn slots_run_no_code_only_as_an_exact_str_or_tuple_of_them() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class T(tuple):\n    pass\nclass S(str):\n    pass\n\
              SHAPES = ['x', ('x', 'y'), ['x'], T(('x',)), (S('x'),), ('x', 1)]\n",
            c"slots.py",
            c"slots",
        )
        .expect("the shapes");
        let shapes: Vec<bool> = module
            .getattr("SHAPES")
            .expect("the shapes")
            .try_iter()
            .expect("a list")
            .map(|shape| slots_run_no_code(&shape.expect("a shape")))
            .collect();
        assert_eq!(shapes, [true, true, false, false, false, false]);
    });
}
