use super::*;
use crate::check::pattern::PATTERN_SIZE_LIMIT;
use valgebra_core::SeqShape;

/// A pattern no index holds compiles once on a thread, a refusal among them,
/// and answers every text after from what it kept, until the query forgets it.
#[test]
fn a_pattern_no_index_holds_compiles_once_until_forgotten() {
    assert!(matches_unindexed("a.*", "abc"));
    assert!(!matches_unindexed("a.*", "xa"));
    assert_eq!(
        unindexed_held(),
        1,
        "the second text reads the kept pattern"
    );
    assert!(!matches_unindexed("(", "("), "a refusal matches nothing");
    assert!(!matches_unindexed("(", ""));
    assert_eq!(unindexed_held(), 2, "a refusal is kept beside the pattern");
    assert!(matches_unindexed("b|c", "c"));
    assert!(
        !matches_unindexed("b|c", "bc"),
        "the kept pattern is anchored"
    );
    forget_unindexed();
    assert_eq!(unindexed_held(), 0);
    assert!(matches_unindexed("a.*", "a"));
}

/// A kind and a refinement of words hold no plan, so none is looked for below them, and a
/// refinement of numbers or of a union, and a union itself, may hold one.
#[test]
fn a_kind_and_a_refinement_of_words_hold_no_plan() {
    let bounded = |base| Schema::refine(base, vec![Constraint::MaxLen(3)]);
    let least = |base| Schema::refine(base, vec![Constraint::Ge(OperandIx::new(0))]);
    let either = || Schema::union([Schema::Int, Schema::Str]);
    for none in [
        Schema::Int,
        Schema::Str,
        bounded(Schema::Str),
        bounded(Schema::Bytes),
    ] {
        assert!(holds_no_plan(&none), "{none:?}");
    }
    for some in [
        least(Schema::Int),
        least(Schema::Float),
        either(),
        least(either()),
    ] {
        assert!(!holds_no_plan(&some), "{some:?}");
    }
}

/// A pattern no index holds is read by the program of a validator holding its text, with
/// none compiled for the query, and the query lets go of it as it ends.
#[test]
fn a_pattern_a_validator_holds_is_read_by_its_program() {
    let text = r"^\w{1,40}shared$";
    let held = program(text).expect("a pattern that builds");
    assert!(matches_unindexed(text, "éshared"));
    let read = UNINDEXED.with_borrow(|read| read.get(text).cloned().flatten());
    assert!(read.is_some_and(|read| Arc::ptr_eq(&read, &held)));
    forget_unindexed();
    assert_eq!(Arc::strong_count(&held), 1);
}

/// A validator's patterns are bounded together by what each keeps: within an
/// allowance of one program's bound two counted Unicode classes fit, and a
/// third is refused with the pattern that takes them past it named. A text met
/// twice is one program, and each place the tree holds a pattern finds its
/// compiled one. The sixteen identifier patterns of one record, refused within
/// that allowance, fit within [`PATTERNS_HELD`].
#[test]
fn a_schemas_patterns_compile_within_one_allowance_together() {
    let refined =
        |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.to_owned())]);
    let words = |count: usize| {
        Schema::Union(
            (0..count)
                .map(|at| refined(&format!(r"\w{{1,255}}x{at}")))
                .collect::<Vec<_>>()
                .into(),
        )
    };
    let within_one =
        |schema: &Schema| compile_patterns_within(PATTERN_SIZE_LIMIT, &schema.patterns());
    let two = words(2);
    let compiled = within_one(&two).expect("two counted classes fit");
    assert_eq!(compiled.len(), 2);
    for pattern in two.patterns() {
        assert!(
            compiled[&(pattern.as_ptr() as usize)]
                .is_match(&format!("é{}", &pattern[pattern.len() - 2..]))
        );
    }
    let refused = within_one(&words(3)).expect_err("a third one passes the bound");
    assert!(
        refused.contains("at most 32 MiB together") && refused.contains("{1,255}x"),
        "{refused}"
    );
    // One text held three times, once in a definition, beside a second text:
    // four places, two programs, each charged once.
    let thrice = Schema::Union(
        vec![
            refined(r"\w{1,255}x0"),
            refined(r"\w{1,255}x0"),
            refined(r"\w{1,255}x1"),
        ]
        .into(),
    );
    let defined = refined(r"\w{1,255}x0");
    let held = [thrice.patterns(), defined.patterns()].concat();
    let compiled = compile_patterns(&held).expect("two programs, each charged once");
    assert_eq!(compiled.len(), 4);
    let identifiers = Schema::Union(
        (0..16)
            .map(|at| refined(&format!(r"^[\w.-]{{1,{}}}$", 40 + at)))
            .collect::<Vec<_>>()
            .into(),
    );
    assert!(
        within_one(&identifiers).is_err(),
        "past one program's bound"
    );
    let held = compile_patterns_within(PATTERNS_HELD, &identifiers.patterns());
    assert_eq!(held.map(|compiled| compiled.len()).ok(), Some(16));
    let invalid = compile_patterns(&["(unclosed"]).expect_err("no pattern");
    assert!(
        invalid.starts_with("invalid regular expression"),
        "{invalid}"
    );
}

/// A union of literals finds a value among its constants' addresses by the
/// bit each sets and then by comparing them in turn, up to
/// [`UNION_POOLED_MAX`] of them, and past that through a set behind the same
/// bits. An address whose bit is set by another is compared and not found, an
/// address whose bit the plan does not hold is never compared, and a constant
/// pinned twice keeps its bit.
#[test]
fn a_union_plan_asks_an_address_its_bit_and_then_compares() {
    let at = |slot: usize| 0x7f00_0000_0000 + 16 * slot;
    let full = Pooled::of(&(0..UNION_POOLED_MAX).map(at).collect::<Vec<_>>());
    assert_eq!(full.held, UNION_POOLED_MAX);
    assert!(full.many.is_empty());
    let wide = Pooled::of(&(0..=UNION_POOLED_MAX).map(at).collect::<Vec<_>>());
    assert_eq!(wide.held, 0);
    assert_eq!(wide.many.len(), UNION_POOLED_MAX + 1);
    for pooled in [&full, &wide] {
        for slot in 0..UNION_POOLED_MAX {
            assert!(pooled.holds(at(slot)), "{slot}");
        }
        // The slot sixty-four on sets the first slot's bit, and is no constant.
        assert_eq!(address_bit(at(64)), address_bit(at(0)));
        assert!(!pooled.holds(at(64)));
        assert!(!pooled.holds(at(40)));
    }
    assert!(wide.holds(at(UNION_POOLED_MAX)));
    assert!(!Pooled::of(&[]).holds(at(0)));
    let twice = Pooled::of(&[at(3), at(3)]);
    assert_eq!(twice.bits, address_bit(at(3)));
    assert!(twice.holds(at(3)));
    // A plan holding an address whose bit it does not hold never finds it.
    let unmasked = Pooled {
        bits: 0,
        held: 1,
        few: [at(0); UNION_POOLED_MAX],
        many: FxHashSet::default(),
    };
    assert!(!unmasked.holds(at(0)));
    let unmasked = Pooled {
        bits: 0,
        held: 0,
        few: [0; UNION_POOLED_MAX],
        many: [at(0)].into_iter().collect(),
    };
    assert!(!unmasked.holds(at(0)));
}

// Tests that need a live interpreter; compiled and run only under the
// `interpreter-tests` feature, which links an embedded Python.
#[cfg(feature = "interpreter-tests")]
mod interpreter {
    use super::super::*;
    use crate::check::walk::literal_matches;
    use pyo3::types::{PyBool, PyString};
    use valgebra_core::ConstIx;

    /// What `plan` says of `value`, read alone as a list's elements are.
    fn decided(plan: &UnionPlan, value: &Bound<'_, PyAny>) -> Option<bool> {
        let answer = plan.decide_one(value);
        assert_eq!(answer, plan.decide_object(value), "{value:?}");
        answer
    }

    #[test]
    fn union_plan_decide_agrees_with_the_linear_scan() {
        // The literal-union fast path must never disagree with the linear scan
        // it replaces: whenever `decide` commits to an answer, that answer
        // equals membership decided by `literal_matches` over the same pooled
        // literals.
        Python::attach(|py| {
            let pool: Vec<Py<PyAny>> = vec![
                1i64.into_pyobject(py).unwrap().into_any().unbind(),
                7i64.into_pyobject(py).unwrap().into_any().unbind(),
                PyString::new(py, "ok").into_any().unbind(),
                PyString::new(py, "yes").into_any().unbind(),
                0.0f64.into_pyobject(py).unwrap().into_any().unbind(),
                7.0f64.into_pyobject(py).unwrap().into_any().unbind(),
                f64::NAN.into_pyobject(py).unwrap().into_any().unbind(),
            ];
            let members: Vec<Schema> = (0..pool.len())
                .map(|i| Schema::Literal(ConstIx::new(i)))
                .collect();
            let plan = literal_union_plan(py, &members, &pool).expect("every member is a literal");
            let nan = pool.last().expect("a constant").bind(py).clone();

            // Types the plan must defer on (returning `None`): a big integer outside
            // i64 and a bool (exact-type rule). A float is told by its number, one zero as
            // the other, and `nan`, the constant itself among them, equals none.
            let candidates: Vec<Bound<'_, PyAny>> = vec![
                1i64.into_pyobject(py).unwrap().into_any(),
                7i64.into_pyobject(py).unwrap().into_any(),
                42i64.into_pyobject(py).unwrap().into_any(),
                (1i128 << 70).into_pyobject(py).unwrap().into_any(),
                PyBool::new(py, true).to_owned().into_any(),
                1.0f64.into_pyobject(py).unwrap().into_any(),
                0.0f64.into_pyobject(py).unwrap().into_any(),
                (-0.0f64).into_pyobject(py).unwrap().into_any(),
                7.0f64.into_pyobject(py).unwrap().into_any(),
                7.0f64.next_up().into_pyobject(py).unwrap().into_any(),
                f64::NAN.into_pyobject(py).unwrap().into_any(),
                nan,
                PyString::new(py, "ok").into_any(),
                PyString::new(py, "no").into_any(),
            ];

            let mut committed = 0;
            for value in &candidates {
                if let Some(decided) = plan.decide(&Value::Py(value)) {
                    committed += 1;
                    let scan = pool
                        .iter()
                        .any(|lit| literal_matches(value, lit.bind(py)).unwrap_or(false));
                    assert_eq!(decided, scan, "fast-path decision disagreed with the scan");
                }
            }
            // The exact int and str values commit, so the check is not vacuous.
            assert!(
                committed >= 4,
                "expected the fast path to commit on exact values"
            );
        });
    }

    /// A pooled `int` or `str` constant is answered by its address, before
    /// its type is read, and an equal object that is another object by its
    /// value: the plan holds the address of each constant it buckets, and of
    /// no other. The integer is a million, since `CPython` 3.15 keeps one
    /// object for each integer up to 1024, which every spelling of it is.
    #[test]
    fn a_union_plan_answers_its_constants_by_address() {
        Python::attach(|py| {
            let pool: Vec<Py<PyAny>> = vec![
                PyString::new(py, "ok").into_any().unbind(),
                1_000_000i64.into_pyobject(py).unwrap().into_any().unbind(),
                PyString::new(py, "yes").into_any().unbind(),
                1.5f64.into_pyobject(py).unwrap().into_any().unbind(),
                (1i128 << 70).into_pyobject(py).unwrap().into_any().unbind(),
                7i64.into_pyobject(py).unwrap().into_any().unbind(),
            ];
            let members: Vec<Schema> = (0..pool.len())
                .map(|i| Schema::Literal(ConstIx::new(i)))
                .collect();
            let plan = literal_union_plan(py, &members, &pool).expect("every member is a literal");
            let address = |slot: usize| pool[slot].bind(py).as_ptr() as usize;
            assert_eq!(
                plan.pooled.few.get(..plan.pooled.held),
                Some(&[0, 1, 2, 5].map(address)[..])
            );
            for slot in [0, 1, 2, 5] {
                assert!(plan.pooled.holds(address(slot)), "{slot}");
                assert_eq!(decided(&plan, pool[slot].bind(py)), Some(true));
            }
            // The float by its number, and the integer past a machine word by the scan.
            for (slot, by_value) in [(3, Some(true)), (4, None)] {
                assert!(!plan.pooled.holds(address(slot)), "{slot}");
                assert_eq!(decided(&plan, pool[slot].bind(py)), by_value);
            }
            let copies = [
                PyString::new(py, "ok").into_any(),
                1_000_000i64.into_pyobject(py).unwrap().into_any(),
            ];
            for (copy, slot) in copies.iter().zip([0, 1]) {
                assert!(!copy.is(pool[slot].bind(py)), "{slot} is another object");
                assert!(!plan.pooled.holds(copy.as_ptr() as usize));
                assert_eq!(decided(&plan, copy), Some(true));
            }
            let other = PyString::new(py, "no").into_any();
            assert_eq!(decided(&plan, &other), Some(false));
        });
    }

    /// Every other constant a table can answer is answered where it is the value:
    /// `None`, a boolean and a `bytes` by their address, a member of an enumeration by
    /// its address and its own `==`, and a float by its number. A float, a boolean and
    /// `None` that are no constant are refused there too. The rest is left to the scan: an
    /// equal object at another address, a member of another class, a class with an
    /// `__eq__` of its own, and a member whose class was given one that refuses it once
    /// the table was built.
    #[test]
    fn a_union_plan_answers_its_other_constants_where_they_are_the_value() {
        use pyo3::types::{PyList, PyModule};
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c"import enum\n\
                  class Hue(enum.Enum):\n\
                  \x20   RED = 1\n\
                  \x20   BLUE = 2\n\
                  class Level(enum.IntEnum):\n\
                  \x20   THREE = 3\n\
                  class Word(enum.StrEnum):\n\
                  \x20   YES = 'yes'\n\
                  class Bit(enum.Flag):\n\
                  \x20   ONE = 1\n\
                  class F(float):\n\
                  \x20   pass\n\
                  class Own:\n\
                  \x20   __hash__ = None\n\
                  \x20   def __eq__(self, other): return self is other\n\
                  BY_ADDRESS = [True, b'raw', 'text', 7]\n\
                  BY_EQUALITY = [Hue.RED, Level.THREE, Word.YES, Bit.ONE]\n\
                  SCANNED = [Own()]\n\
                  OUTSIDE = [Hue.BLUE, bytes([114, 97, 119]), Own(), F(1.5)]\n\
                  REFUSED = [False, 2.5]\n\
                  def spoil():\n\
                  \x20   Hue.__eq__ = lambda self, other: False\n",
                c"constants.py",
                c"constants",
            )
            .expect("the module compiles");
            let listed = |name: &str| -> Vec<Py<PyAny>> {
                let list = module.getattr(name).expect("the list is defined");
                let list = list.cast_into::<PyList>().expect("a list");
                list.iter().map(Bound::unbind).collect()
            };
            let by_address = listed("BY_ADDRESS");
            let by_equality = listed("BY_EQUALITY");
            let scanned = listed("SCANNED");
            let pool: Vec<Py<PyAny>> = [&by_address, &by_equality, &scanned]
                .into_iter()
                .flatten()
                .map(|one| one.clone_ref(py))
                .collect();
            let members: Vec<Schema> = std::iter::once(Schema::NoneType)
                .chain((0..pool.len()).map(|i| Schema::Literal(ConstIx::new(i))))
                .collect();
            let plan = literal_union_plan(py, &members, &pool).expect("every member is a constant");
            let none = py.None();
            for one in by_address.iter().chain([&none]) {
                let one = one.bind(py);
                assert!(plan.pooled.holds(one.as_ptr() as usize), "{one:?}");
                assert_eq!(decided(&plan, one), Some(true), "{one:?}");
            }
            for one in &by_equality {
                let one = one.bind(py);
                assert!(!plan.pooled.holds(one.as_ptr() as usize), "{one:?}");
                assert_eq!(decided(&plan, one), Some(true), "{one:?}");
            }
            for one in scanned.iter().chain(&listed("OUTSIDE")) {
                assert_eq!(decided(&plan, one.bind(py)), None, "{one:?}");
            }
            for one in &listed("REFUSED") {
                assert_eq!(decided(&plan, one.bind(py)), Some(false), "{one:?}");
            }
            let without = literal_union_plan(py, &members[1..2], &pool).expect("a boolean");
            assert_eq!(decided(&without, none.bind(py)), Some(false));
            module.call_method0("spoil").expect("the class takes it");
            let [red, three, ..] = &by_equality[..] else {
                panic!("four members")
            };
            assert_eq!(decided(&plan, red.bind(py)), None);
            assert_eq!(decided(&plan, three.bind(py)), Some(true));
        });
    }

    /// The table answers a parsed JSON string and machine integer as the scan
    /// answers the object `json.loads` builds of it, against literals of every
    /// kind the table buckets and every kind it leaves out: a `str` subclass,
    /// the members of a `StrEnum` and an `IntEnum`, a `str` holding a lone
    /// surrogate, a big integer, a boolean, `None` and a float. Every parsed
    /// string, integer, boolean and `null` is answered, and every other parsed value is
    /// left to the scan; the table's answer for a live object answers none of them.
    #[test]
    fn union_plan_decides_a_parsed_value_as_the_scan_does() {
        use pyo3::types::{PyList, PyModule};
        Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c"import enum\n\
                  class Text(str):\n\
                  \x20   pass\n\
                  class Color(enum.StrEnum):\n\
                  \x20   RED = 'red'\n\
                  class Level(enum.IntEnum):\n\
                  \x20   THREE = 3\n\
                  POOL = ['ok', '', '\\u00e9', Text('zz'), Color.RED, '\\ud800', 1, 7,\n\
                  \x20   Level.THREE, 2**70, True, None, 1.5]\n",
                c"pool.py",
                c"pool",
            )
            .expect("the module compiles");
            let pool: Vec<Py<PyAny>> = module
                .getattr("POOL")
                .expect("the pool is defined")
                .cast_into::<PyList>()
                .expect("a list")
                .iter()
                .map(Bound::unbind)
                .collect();
            let members: Vec<Schema> = (0..pool.len())
                .map(|i| Schema::Literal(ConstIx::new(i)))
                .collect();
            let plan = literal_union_plan(py, &members, &pool).expect("every member is a literal");
            let parsed = JsonValue::parse(
                r#"["ok", "", "\u00e9", "zz", "red", "no", 1, 7, 3, 42, -1,
                    1180591620717411303424, true, false, null, 1.5, 2.5, [], {}]"#
                    .as_bytes(),
                false,
            )
            .expect("the JSON parses");
            let JsonValue::Array(parsed) = parsed else {
                panic!("an array")
            };
            let (mut committed, mut admitted) = (0, 0);
            for json in parsed.iter() {
                let built = Value::Json(py, json).to_python().expect("the value builds");
                let scan = pool
                    .iter()
                    .any(|lit| literal_matches(&built, lit.bind(py)).unwrap_or(false));
                assert_eq!(plan.decide(&Value::Json(py, json)), None, "{json:?}");
                let decided = plan.decide_parsed(json);
                let answerable = matches!(
                    json,
                    JsonValue::Str(_)
                        | JsonValue::Int(_)
                        | JsonValue::Bool(_)
                        | JsonValue::Null
                        | JsonValue::Float(_)
                );
                assert_eq!(decided.is_some(), answerable, "{json:?}");
                if let Some(decided) = decided {
                    assert_eq!(decided, scan, "{json:?}");
                    committed += 1;
                    admitted += usize::from(decided);
                }
            }
            assert_eq!(
                committed, 16,
                "every parsed value but the big integer and the containers"
            );
            assert_eq!(
                admitted, 8,
                "\"ok\", \"\", \"\u{e9}\", 1, 7, true, null and 1.5"
            );
            let either = literal_union_plan(
                py,
                &[Schema::NoneType, members[0].clone()],
                &[PyBool::new(py, false).to_owned().into_any().unbind()],
            )
            .expect("every member is a constant");
            for (json, held) in [
                (JsonValue::Null, true),
                (JsonValue::Bool(false), true),
                (JsonValue::Bool(true), false),
            ] {
                assert_eq!(either.decide_parsed(&json), Some(held), "{json:?}");
            }
        });
    }

    /// What holds no plan is told by its nodes, before a plan is built of its members: over
    /// operands a machine word and a float hold, a schema is told a leaf where it has a plan.
    #[test]
    fn a_leaf_is_told_before_its_plan_is_built() {
        Python::attach(|py| {
            let pool = [1i64.into_pyobject(py).unwrap().into_any().unbind()];
            let at = OperandIx::new(0);
            let refined = |base: &Schema, constraint: Constraint| Schema::Refine {
                base: Arc::new(base.clone()),
                constraints: [constraint].into(),
            };
            let kinds = [
                Schema::ANYTHING,
                Schema::Int,
                Schema::Float,
                Schema::Str,
                Schema::Bool,
                Schema::Literal(ConstIx::new(0)),
                Schema::list(valgebra_core::SeqShape::homogeneous(Schema::Int)),
            ];
            let mut schemas = kinds.to_vec();
            for base in &kinds {
                for constraint in [
                    Constraint::Ge(at),
                    Constraint::Gt(at),
                    Constraint::Le(at),
                    Constraint::Lt(at),
                    Constraint::MultipleOf(at),
                    Constraint::MinLen(1),
                ] {
                    schemas.push(refined(base, constraint));
                }
            }
            let (mut told, mut others) = (0, 0);
            for schema in &schemas {
                for schema in [
                    schema.clone(),
                    Schema::Complement(Arc::new(schema.clone())),
                    Schema::Union([Schema::Bool, schema.clone()].into()),
                    Schema::Intersection([schema.clone(), Schema::Int].into()),
                ] {
                    let leaf = is_a_leaf(&schema, &[]);
                    let plan = LeafPlan::of(&schema, &pool, py, &[]);
                    assert_eq!(leaf, plan.is_some(), "{schema:?}");
                    *(if leaf { &mut told } else { &mut others }) += 1;
                }
            }
            assert!(
                told > 50 && others > 50,
                "{told} leaves and {others} others"
            );
        });
    }

    /// The plan of the outermost leaf of each place is held where the walk asks for it: by
    /// its node where it stands alone, by its members where it is a union the tables are
    /// asked for, and by the element where a list or a mapping of `str` keys reads it. What
    /// has a reader of its own holds none, and nor does what lies in a leaf.
    #[test]
    fn a_plan_is_held_for_the_outermost_leaf_of_each_place() {
        use valgebra_core::{Attribute, DefIx, Field, Openness, SeqShape};
        Python::attach(|py| {
            let pool = [1i64.into_pyobject(py).unwrap().into_any().unbind()];
            let refined = |base: Schema, constraint: Constraint| Schema::Refine {
                base: Arc::new(base),
                constraints: [constraint].into(),
            };
            let (at, one) = (OperandIx::new(0), || Constraint::Ge(OperandIx::new(0)));
            let (bound, step) = (|| refined(Schema::Int, one()), Constraint::MultipleOf(at));
            let not = |schema: Schema| Schema::Complement(Arc::new(schema));
            let union = |members: Vec<Schema>| Schema::Union(members.into());
            let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
            let integer = || {
                let whole = refined(Schema::Float, Constraint::MultipleOf(at));
                meet(vec![union(vec![Schema::Int, whole]), not(Schema::Bool)])
            };
            let list = |schema: Schema| Schema::list(SeqShape::homogeneous(schema));
            let set = |schema: Schema| Schema::Coll {
                container: valgebra_core::CollKind::Set,
                element: Arc::new(schema),
            };
            let mapping = |schema: Schema| Schema::KeyedMap {
                fields: Vec::new().into(),
                defaults: vec![MapClause {
                    key: Schema::Str,
                    value: schema,
                }]
                .into(),
            };
            let field = |name: &str, schema: Schema| Field {
                name: name.into(),
                schema,
                required: true,
            };
            let record = Schema::record(
                vec![field("a", bound()), field("b", Schema::Str)],
                Openness::Closed,
            );
            let attribute = Schema::AttrRecord {
                fields: [Attribute {
                    name: "a".into(),
                    schema: integer(),
                }]
                .into(),
            };
            let defs = [
                union(vec![Schema::Int, list(Schema::Ref(DefIx::new(0)))]),
                union(vec![Schema::Int, set(Schema::Ref(DefIx::new(1)))]),
            ];
            let guarded = |def: usize| meet(vec![Schema::Ref(DefIx::new(def)), not(Schema::Str)]);
            let ranges = || union(vec![bound(), refined(Schema::Float, one())]);
            for (schema, nodes, unions, listed) in [
                (bound(), 1, 0, 0),
                (integer(), 1, 0, 0),
                (not(Schema::Str), 1, 0, 0),
                (ranges(), 0, 1, 0),
                // A union that begins with a kind or a constant holds its branches' plans.
                (union(vec![Schema::NoneType, bound()]), 1, 0, 0),
                (
                    union(vec![Schema::Literal(ConstIx::new(0)), bound()]),
                    1,
                    0,
                    0,
                ),
                (union(vec![Schema::Int, Schema::Str]), 0, 0, 0),
                // A container reads each value against a refinement by its own reader.
                (list(bound()), 0, 0, 0),
                (set(bound()), 0, 0, 0),
                (mapping(bound()), 0, 0, 0),
                (
                    Schema::tuple(SeqShape::fixed([bound(), Schema::Str])),
                    1,
                    0,
                    0,
                ),
                (list(integer()), 0, 0, 1),
                (mapping(integer()), 0, 0, 1),
                (set(integer()), 1, 0, 0),
                (list(set(integer())), 1, 0, 0),
                (refined(list(integer()), Constraint::MinLen(1)), 0, 0, 1),
                (record, 1, 0, 0),
                (attribute, 1, 0, 0),
                (refined(Schema::Str, Constraint::MinLen(1)), 0, 0, 0),
                (refined(Schema::Int, step.clone()), 0, 0, 0),
                (refined(Schema::Float, step), 1, 0, 0),
                // The first definition is a tree of scalars, and the second is not.
                (guarded(0), 1, 0, 0),
                (meet(vec![guarded(0), bound()]), 1, 0, 0),
                (guarded(1), 1, 0, 0),
                (meet(vec![guarded(1), bound()]), 2, 0, 0),
            ] {
                let index = build_index(py, &schema, &defs, &pool);
                let held = index.leaves.as_ref();
                let held = held.map_or((0, 0), |held| (held.nodes.len(), held.unions.len()));
                let read = index.readings.as_ref().map_or(0, |held| held.leaves.len());
                assert_eq!((held, read), ((nodes, unions), listed), "{schema:?}");
                assert_eq!(index.tables_past_literals, unions > 0, "{schema:?}");
            }
        });
    }

    /// A record pinning `kind` to `tag`, beside an optional `v`.
    fn kind_record(tag: Schema) -> Schema {
        use valgebra_core::Field;

        Schema::KeyedMap {
            fields: vec![
                Field {
                    name: "v".into(),
                    schema: Schema::Int,
                    required: false,
                },
                Field {
                    name: "kind".into(),
                    schema: tag,
                    required: true,
                },
            ]
            .into(),
            defaults: Vec::new().into(),
        }
    }

    /// A union of records one required key pins to constants no two share is
    /// tagged by it: an exact tag names its record or none, and any other tag
    /// is the scan's. Records sharing a constant, a key pinned to no constant,
    /// and fewer records than reading the tag first pays for are no tagged
    /// union.
    #[test]
    fn a_tagged_plan_names_the_record_its_tag_pins() {
        Python::attach(|py| {
            let pool: Vec<Py<PyAny>> = vec![
                PyString::new(py, "a").into_any().unbind(),
                1i64.into_pyobject(py).unwrap().into_any().unbind(),
                PyString::new(py, "b").into_any().unbind(),
                PyString::new(py, "c").into_any().unbind(),
            ];
            let record = kind_record;
            let literal = |slot: usize| Schema::Literal(ConstIx::new(slot));
            let both = Schema::Union(vec![literal(1), literal(2)].into());
            let three = [record(literal(0)), record(both), record(literal(3))];
            assert_eq!(three.len(), TAGGED_MIN_RECORDS);
            let plan = tagged_union_plan(py, &three, &pool).expect("one key pins every record");
            assert!(tagged_union_plan(py, &three[1..], &pool).is_none());
            assert_eq!(plan.key.bind(py).to_str().unwrap(), "kind");
            let tag = |value: Bound<'_, PyAny>| plan.branch(&value);
            assert_eq!(
                tag(PyString::new(py, "a").into_any()),
                Some(Tagged::Branch(0))
            );
            assert_eq!(
                tag(PyString::new(py, "b").into_any()),
                Some(Tagged::Branch(1))
            );
            assert_eq!(
                tag(1i64.into_pyobject(py).unwrap().into_any()),
                Some(Tagged::Branch(1))
            );
            assert_eq!(
                tag(PyString::new(py, "z").into_any()),
                Some(Tagged::Nothing)
            );
            assert_eq!(tag(PyBool::new(py, true).to_owned().into_any()), None);
            assert_eq!(
                tag((1i128 << 70).into_pyobject(py).unwrap().into_any()),
                None
            );
            let shared = [record(literal(0)), record(literal(0)), record(literal(3))];
            assert!(tagged_union_plan(py, &shared, &pool).is_none());
            let unpinned = [record(literal(0)), record(Schema::Str), record(literal(3))];
            assert!(tagged_union_plan(py, &unpinned, &pool).is_none());
        });
    }

    /// A number names its record by its type and its value: a record pinned to a number
    /// JSON writes two ways holds both constants, two records may pin `2` and `2.0`, and the
    /// zeros are one `float`. A parsed document's tag is read as the object it parses to.
    #[test]
    fn a_number_names_the_record_that_pins_it() {
        Python::attach(|py| {
            let int = |number: i64| PyInt::new(py, number).into_any();
            let float = |number: f64| PyFloat::new(py, number).into_any();
            let constants = [
                int(1),
                float(1.0),
                int(2),
                float(2.0),
                float(-0.0),
                float(0.5),
            ];
            let pool: Vec<Py<PyAny>> = constants.map(Bound::unbind).into();
            let literal = |slot: usize| Schema::Literal(ConstIx::new(slot));
            let one = Schema::Union(vec![literal(0), literal(1)].into());
            let members = [one, literal(2), literal(3), literal(4)].map(kind_record);
            let plan = tagged_union_plan(py, &members, &pool).expect("one key pins every record");
            for (tag, parsed, named) in [
                (int(1), JsonValue::Int(1), Tagged::Branch(0)),
                (float(1.0), JsonValue::Float(1.0), Tagged::Branch(0)),
                (int(2), JsonValue::Int(2), Tagged::Branch(1)),
                (float(2.0), JsonValue::Float(2.0), Tagged::Branch(2)),
                (float(0.0), JsonValue::Float(0.0), Tagged::Branch(3)),
                (int(0), JsonValue::Int(0), Tagged::Nothing),
                (float(1.5), JsonValue::Float(1.5), Tagged::Nothing),
                (float(f64::NAN), JsonValue::Float(f64::NAN), Tagged::Nothing),
            ] {
                assert_eq!(plan.branch(&tag), Some(named), "{tag}");
                let entries = [(Cow::Borrowed("kind"), parsed)];
                assert_eq!(plan.parsed_branch(&entries), Some(named), "{tag}");
            }
            // Three records told apart by floats alone are read in turn, and four are not.
            let floats = [1, 3, 4, 5].map(|slot| kind_record(literal(slot)));
            assert!(tagged_union_plan(py, &floats[..3], &pool).is_none());
            assert!(tagged_union_plan(py, &floats, &pool).is_some());
            let one_int = [0, 3, 4].map(|slot| kind_record(literal(slot)));
            assert!(tagged_union_plan(py, &one_int, &pool).is_some());
            let words = ["a", "b", "c"].map(|word| kind_record(patterned(&format!("^{word}$"))));
            assert!(tagged_union_plan(py, &words, &pool).is_some());
            let shared = [0, 2, 2].map(|slot| kind_record(literal(slot + 1)));
            assert!(tagged_union_plan(py, &shared, &pool).is_none());
            let other = [literal(1), literal(3), Schema::Float].map(kind_record);
            assert!(tagged_union_plan(py, &other, &pool).is_none());
        });
    }

    /// A `str` refined by `pattern`.
    fn patterned(pattern: &str) -> Schema {
        Schema::Refine {
            base: Schema::Str.into(),
            constraints: vec![Constraint::Regex(pattern.into())].into(),
        }
    }

    /// A meet or a rule over a record is read at the record's tag, and a tag met with
    /// its type, or under a rule, at its constants, as every value of either is one of
    /// what it narrows. A meet of no record, a tag narrowing no constant, and one a
    /// record leaves optional leave the union a scan.
    #[test]
    fn a_narrowed_record_and_a_narrowed_tag_fill_the_table() {
        Python::attach(|py| {
            let pool: Vec<Py<PyAny>> = ["a", "b", "c", "d"]
                .map(|text| PyString::new(py, text).into_any().unbind())
                .into();
            let literal = |at: usize| Schema::Literal(ConstIx::new(at));
            let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
            let ruled = |base: Schema| Schema::Refine {
                base: base.into(),
                constraints: vec![Constraint::MinLen(1)].into(),
            };
            let either = Schema::Union(vec![literal(2), literal(3)].into());
            let members = |last: Schema| {
                [
                    ruled(kind_record(meet(vec![Schema::Str, literal(0)]))),
                    meet(vec![Schema::Int, ruled(kind_record(ruled(literal(1))))]),
                    last,
                ]
            };
            let typed = kind_record(meet(vec![Schema::Str, either]));
            let plan = tagged_union_plan(py, &members(typed), &pool).expect("one key pins each");
            for (tag, named) in [
                ("a", Tagged::Branch(0)),
                ("b", Tagged::Branch(1)),
                ("c", Tagged::Branch(2)),
                ("d", Tagged::Branch(2)),
                ("e", Tagged::Nothing),
            ] {
                let tag = PyString::new(py, tag).into_any();
                assert_eq!(plan.branch(&tag), Some(named), "{tag}");
            }
            for other in [
                meet(vec![Schema::Str, Schema::Int]),
                kind_record(meet(vec![Schema::Str, ruled(Schema::Str)])),
                kind_record(meet(vec![Schema::Str, literal(1)])),
                ruled(Schema::Str),
            ] {
                assert!(tagged_union_plan(py, &members(other), &pool).is_none());
            }
            let positions = |schema: &Schema| pinned_constants(schema);
            assert_eq!(
                positions(&meet(vec![Schema::Str, literal(3)])),
                Some(vec![3])
            );
            assert_eq!(positions(&ruled(literal(2))), Some(vec![2]));
            assert_eq!(positions(&meet(vec![Schema::Str, patterned("a")])), None);
        });
    }

    /// A pattern that lists its words puts them in the tables beside the constants: a
    /// union's, where a text is a member exactly where a member lists it, and a tag's,
    /// which names the record whose pattern lists it. A pattern listing none, one beside
    /// another constraint, and one refining another base leave the union a scan, and so
    /// do two records that share a word.
    #[test]
    fn a_pattern_of_words_fills_the_tables() {
        Python::attach(|py| {
            let pool: Vec<Py<PyAny>> = vec![PyString::new(py, "a").into_any().unbind()];
            let literal = || Schema::Literal(ConstIx::new(0));
            let text = |text: &str| PyString::new(py, text).into_any();
            let members = [literal(), patterned("^(?:red|green)$"), patterned("x")];
            let plan = literal_union_plan(py, &members, &pool).expect("every member lists");
            for held in ["a", "red", "green", "x"] {
                assert_eq!(decided(&plan, &text(held)), Some(true), "{held}");
            }
            assert_eq!(decided(&plan, &text("re")), Some(false));
            let ranged = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
                base: base.into(),
                constraints: constraints.into(),
            };
            let word = || Constraint::Regex("x".into());
            for other in [
                patterned("a+"),
                Schema::Str,
                ranged(Schema::Str, vec![word(), Constraint::MinLen(1)]),
                ranged(Schema::Str, vec![Constraint::MinLen(1)]),
                ranged(patterned("y"), vec![word()]),
            ] {
                assert!(literal_union_plan(py, &[literal(), other], &pool).is_none());
            }
            let records = |third: &str| {
                [
                    kind_record(literal()),
                    kind_record(patterned("^(?:red|green|red)$")),
                    kind_record(patterned(third)),
                ]
            };
            let plan = tagged_union_plan(py, &records("x"), &pool).expect("one key pins each");
            for (tag, named) in [
                ("a", Tagged::Branch(0)),
                ("green", Tagged::Branch(1)),
                ("x", Tagged::Branch(2)),
                ("y", Tagged::Nothing),
            ] {
                assert_eq!(plan.branch(&text(tag)), Some(named), "{tag}");
            }
            let either = Schema::Union(vec![literal(), patterned("b|c")].into());
            let mixed = [
                kind_record(either),
                kind_record(patterned("d")),
                kind_record(patterned("e")),
            ];
            let plan = tagged_union_plan(py, &mixed, &pool).expect("one key pins each");
            for (tag, named) in [("a", 0), ("c", 0), ("e", 2)] {
                assert_eq!(
                    plan.branch(&text(tag)),
                    Some(Tagged::Branch(named)),
                    "{tag}"
                );
            }
            for shared in ["x|red", "a", "x+"] {
                assert!(
                    tagged_union_plan(py, &records(shared), &pool).is_none(),
                    "{shared}"
                );
            }
        });
    }

    /// A tag that is a pooled `str` or `int` constant names its record by the
    /// constant's address, which the plan holds for each of them, beside the bit
    /// each address sets, for the `str`s alone where the two are past
    /// [`TAGGED_POOLED_MAX`], and for none where the `str`s are. The bit turns an
    /// address away before any is compared, and a constant pinned twice keeps
    /// its bit.
    #[test]
    fn a_tagged_plan_finds_its_constants_by_address() {
        Python::attach(|py| {
            let pool: Vec<Py<PyAny>> = vec![
                PyString::new(py, "a").into_any().unbind(),
                1i64.into_pyobject(py).unwrap().into_any().unbind(),
                PyString::new(py, "b").into_any().unbind(),
                PyString::new(py, "c").into_any().unbind(),
            ];
            let record = kind_record;
            let literal = |slot: usize| Schema::Literal(ConstIx::new(slot));
            let both = Schema::Union(vec![literal(1), literal(2)].into());
            let three = [record(literal(0)), record(both), record(literal(3))];
            let plan = tagged_union_plan(py, &three, &pool).expect("one key pins every record");
            let found = [(0, 0), (2, 1), (3, 2), (1, 1)].map(|(slot, position)| {
                let constant = pool[slot].bind(py);
                assert_eq!(plan.branch(constant), Some(Tagged::Branch(position)));
                let address = constant.as_ptr() as usize;
                assert_eq!(plan.constant_at(address), Some(position));
                (address, position)
            });
            assert_eq!(*plan.pooled, found);
            let bits = found.map(|(address, _)| address_bit(address));
            assert_eq!(plan.pooled_bits, bits.iter().fold(0, |all, bit| all | bit));

            // Past the most addresses a plan compares, a tag is read by its text.
            let words: Vec<Py<PyAny>> = (0..=TAGGED_POOLED_MAX)
                .map(|at| PyString::new(py, &format!("w{at}")).into_any().unbind())
                .collect();
            let records = |count: usize| {
                let rest = Schema::Union((2..count).map(literal).collect());
                [record(literal(0)), record(literal(1)), record(rest)]
            };
            let full = tagged_union_plan(py, &records(TAGGED_POOLED_MAX), &words)
                .expect("one key pins every record");
            assert_eq!(full.pooled.len(), TAGGED_POOLED_MAX);
            let wide = tagged_union_plan(py, &records(words.len()), &words)
                .expect("one key pins every record");
            assert!(wide.pooled.is_empty());
            assert_eq!(wide.pooled_bits, 0);
            // An `int` past the most is left out, and the `str`s are found as before.
            let mut beside: Vec<Py<PyAny>> = words.iter().map(|word| word.clone_ref(py)).collect();
            beside[TAGGED_POOLED_MAX] = PyInt::new(py, 1).into_any().unbind();
            let mixed = tagged_union_plan(py, &records(beside.len()), &beside)
                .expect("one key pins every record");
            assert_eq!(*mixed.pooled, *full.pooled);
            beside.swap(0, TAGGED_POOLED_MAX);
            let most = tagged_union_plan(py, &records(TAGGED_POOLED_MAX), &beside)
                .expect("one key pins every record");
            assert_eq!(most.pooled.len(), TAGGED_POOLED_MAX);
            assert_eq!(most.constant_at(beside[0].as_ptr() as usize), Some(0));
            beside.swap(0, TAGGED_POOLED_MAX);
            assert_eq!(
                mixed.branch(beside[TAGGED_POOLED_MAX].bind(py)),
                Some(Tagged::Branch(2))
            );
            for (at, position) in [(0, 0), (1, 1), (TAGGED_POOLED_MAX, 2)] {
                assert_eq!(
                    wide.branch(words[at].bind(py)),
                    Some(Tagged::Branch(position))
                );
            }
            // An address's bit is read from the six bits above its four lowest.
            for (address, bit) in [(0, 0), (15, 0), (16, 1), (16 * 63 + 15, 63), (16 * 64, 0)] {
                assert_eq!(address_bit(address), 1 << bit, "{address:#x}");
            }
            // A plan holding an address whose bit it does not hold never finds it.
            let unmasked = TaggedPlan {
                key: PyString::intern(py, "kind").unbind(),
                name: "kind".into(),
                ints: FxHashMap::default(),
                floats: FxHashMap::default(),
                strs: ByText::default(),
                pooled: found.into(),
                pooled_bits: 0,
            };
            for (address, _) in found {
                assert_eq!(unmasked.constant_at(address), None);
            }
            // A constant a record pins twice keeps its bit.
            let twice = Schema::Union(vec![literal(0), literal(0)].into());
            let ints: Vec<Py<PyAny>> = vec![
                pool[0].clone_ref(py),
                2i64.into_pyobject(py).unwrap().into_any().unbind(),
                3i64.into_pyobject(py).unwrap().into_any().unbind(),
            ];
            let pinned = [record(twice), record(literal(1)), record(literal(2))];
            let doubled = tagged_union_plan(py, &pinned, &ints).expect("one key pins every record");
            let addresses = [0, 1, 2].map(|slot: usize| ints[slot].as_ptr() as usize);
            let bits = addresses.map(address_bit);
            assert_eq!(doubled.pooled_bits, bits[0] | bits[1] | bits[2]);
            assert_eq!(doubled.constant_at(addresses[0]), Some(0));
        });
    }

    /// The index plans an attribute record's names and a record's keys, each
    /// interned once, and hands every one of them to the validator's
    /// traversal ([`ValidatorIndex::interned_names`]); an attribute record with
    /// no attribute has nothing to plan.
    #[test]
    fn the_index_interns_the_names_it_plans_and_hands_them_over() {
        Python::attach(|py| {
            let attribute = |name: &str| valgebra_core::Attribute {
                name: name.into(),
                schema: Schema::Int,
            };
            let attrs = Schema::attr_record(vec![attribute("x"), attribute("y")]);
            let record = Schema::record(
                vec![valgebra_core::Field {
                    name: "a".into(),
                    schema: Schema::Str,
                    required: true,
                }],
                valgebra_core::Openness::Closed,
            );
            let schema = Schema::union([attrs, record, Schema::attr_record(Vec::new())]);
            let index = build_index(py, &schema, &[], &[]);
            assert_eq!(index.attrs.len(), 1, "one attribute record holds names");
            let mut names: Vec<String> = index
                .interned_names()
                .map(|name| name.bind(py).to_string())
                .collect();
            names.sort();
            assert_eq!(names, ["a", "x", "y"]);
        });
    }
}

/// Two validators holding one text hold one program while either lives
/// ([`program`]), and the table keeps none alive: once both are gone, the text
/// compiles again.
#[test]
fn validators_holding_one_text_hold_one_program() {
    let text = r"^\w{1,40}held$";
    let program_of = |compiled: &RegexIndex| {
        compiled
            .values()
            .next()
            .map(Arc::clone)
            .expect("one pattern, one program")
    };
    let first = compile_patterns(&[text]).expect("a pattern that builds");
    let second = compile_patterns(&[text]).expect("a pattern that builds");
    let held = program_of(&first);
    assert!(Arc::ptr_eq(&held, &program_of(&second)));
    let gone = Arc::downgrade(&held);
    drop((held, first, second));
    assert!(gone.upgrade().is_none(), "the table keeps no program alive");
    let again = compile_patterns(&[text]).expect("a pattern that builds");
    assert!(program_of(&again).is_match("éheld"));
}

/// The table drops the entries of programs gone each time it reaches the
/// length it last doubled to, and keeps every program a validator holds: the
/// next length is twice the entries left, and the first is two.
#[test]
fn the_program_table_drops_the_programs_gone_as_it_doubles() {
    let mut programs = Programs::default();
    let compiled = |text: &str| Arc::new(compile_pattern(text).expect("a pattern that builds"));
    let texts = |programs: &Programs| {
        let mut held: Vec<String> = programs.by_text.keys().map(ToString::to_string).collect();
        held.sort();
        held
    };
    let (a, b, d) = (compiled("a"), compiled("b"), compiled("d"));
    programs.hold("a", &a);
    assert_eq!(programs.prune_at, 2, "the first length is two");
    programs.hold("b", &b);
    programs.hold("c", &compiled("c"));
    assert_eq!(programs.prune_at, 4, "twice the two entries left");
    assert_eq!(texts(&programs), ["a", "b", "c"]);
    programs.hold("d", &d);
    programs.hold("e", &compiled("e"));
    assert_eq!(programs.prune_at, 6, "twice the three entries left");
    assert_eq!(
        texts(&programs),
        ["a", "b", "d", "e"],
        "the program gone is dropped, the ones held kept"
    );
}

/// A leaf over `float`s of order bounds alone is the interval they admit:
/// each end closed or open, a `nan` in none, an infinity where the bounds put
/// it; a leaf with a step, with no bound or with a `nan` operand is none.
#[test]
fn a_float_leaf_of_order_bounds_is_an_interval() {
    use pyo3::basic::CompareOp::{Ge, Gt, Le, Lt};
    let floats = |tests: &[FloatTest]| Leaf::Floats(tests.to_vec().into());
    let order = FloatTest::Order;
    let range = Interval::of(&floats(&[order(Ge, 0.0), order(Lt, 5.0)])).expect("bounds");
    for (number, want) in [
        (0.0, true),
        (-0.0, true),
        (4.5, true),
        (5.0, false),
        (-1.0, false),
        (f64::NAN, false),
        (f64::INFINITY, false),
    ] {
        assert_eq!(range.holds(number), want, "{number}");
    }
    let open = Interval::of(&floats(&[order(Gt, 0.0), order(Le, 5.0)])).expect("bounds");
    assert_eq!((open.holds(0.0), open.holds(5.0)), (false, true));
    let below = Interval::of(&floats(&[order(Ge, f64::NEG_INFINITY)])).expect("a bound");
    assert_eq!(
        (
            below.holds(f64::NEG_INFINITY),
            below.holds(f64::INFINITY),
            below.holds(f64::NAN)
        ),
        (true, true, false)
    );
    let met = Leaf::All(
        vec![
            floats(&[order(Ge, 1.0)]),
            floats(&[order(Gt, 1.0), order(Le, 3.0)]),
        ]
        .into(),
    );
    let met = Interval::of(&met).expect("a meet of bounds");
    assert_eq!(
        (met.holds(1.0), met.holds(1.5), met.holds(3.0)),
        (false, true, true)
    );
    // Two ends at one number are one end, open where either is, on each side
    // and in either order; `-0.0` and `0.0` are one number.
    for tests in [
        [order(Le, 3.0), order(Lt, 3.0)],
        [order(Lt, 3.0), order(Le, 3.0)],
    ] {
        let range = Interval::of(&floats(&tests)).expect("bounds");
        assert_eq!((range.holds(3.0), range.holds(2.5)), (false, true));
    }
    for tests in [
        [order(Ge, 1.0), order(Gt, 1.0)],
        [order(Gt, 1.0), order(Ge, 1.0)],
    ] {
        let range = Interval::of(&floats(&tests)).expect("bounds");
        assert_eq!((range.holds(1.0), range.holds(1.5)), (false, true));
    }
    let zero = Interval::of(&floats(&[order(Le, 0.0), order(Lt, -0.0)])).expect("bounds");
    assert_eq!(
        (zero.holds(0.0), zero.holds(-0.0), zero.holds(-1.0)),
        (false, false, true)
    );
    assert_eq!(Interval::of(&floats(&[])), None);
    assert_eq!(
        Interval::of(&floats(&[order(Ge, 0.0), FloatTest::Step(1.0)])),
        None
    );
    assert_eq!(Interval::of(&floats(&[order(Ge, f64::NAN)])), None);
    assert_eq!(
        Interval::of(&Leaf::Not(Box::new(floats(&[order(Ge, 0.0)])))),
        None
    );
}

fn field(name: &str, schema: Schema, required: bool) -> valgebra_core::Field {
    valgebra_core::Field {
        name: name.into(),
        schema,
        required,
    }
}

/// The keys a record read among alternatives asks for first are those of the
/// required fields reaching a reference, where it reads another field before
/// them and holds no tag, a required field decided by its own value. An
/// optional field decided by its own value is no tag: a value it admits by its
/// absence goes on to the reference.
#[test]
fn a_record_asks_first_for_its_references_where_no_tag_refuses_first() {
    let list = || Schema::list(SeqShape::homogeneous(Schema::Int));
    let reference = || Schema::Ref(DefIx::new(0));
    let read = |fields: &[valgebra_core::Field]| {
        let (order, asked) = read_order(fields);
        (order.to_vec(), asked.to_vec())
    };
    assert_eq!(
        read(&[field("a", reference(), true), field("b", list(), true)]),
        (vec![1, 0], vec![0])
    );
    assert_eq!(
        read(&[field("a", reference(), true), field("t", Schema::Int, true)]),
        (vec![1, 0], vec![]),
        "only a tag is read before the reference"
    );
    assert_eq!(
        read(&[
            field("a", reference(), true),
            field("b", list(), true),
            field("t", Schema::Int, true),
        ]),
        (vec![2, 1, 0], vec![]),
        "the tag refuses a value without its key first"
    );
    assert_eq!(
        read(&[
            field("a", reference(), true),
            field("t", Schema::Int, false)
        ]),
        (vec![1, 0], vec![0]),
        "an optional tag admits a value without its key"
    );
    assert_eq!(
        read(&[field("a", reference(), false), field("b", list(), true)]),
        (vec![1, 0], vec![]),
        "an optional reference refuses no value without its key"
    );
    assert_eq!(
        read(&[field("a", list(), true), field("b", reference(), true)]),
        (vec![], vec![]),
        "an order that is the declared one asks for nothing"
    );
}

// The plans a built index holds, which a live interpreter builds.
#[cfg(feature = "interpreter-tests")]
mod alternatives {
    use super::*;
    use valgebra_core::{CollKind, Openness};

    /// A record reads an order of its own only where it is read among
    /// alternatives ([`order_alternatives`]): under a member of a union, the
    /// operand of a complement or a clause of a map that has two, and anywhere
    /// below one of them, through fields, elements, intersections, refinements
    /// and references, a recursive one included. Anywhere else it reads its
    /// declared order after its early fields: here the tag, which the order
    /// reads first.
    #[test]
    fn a_record_reads_its_own_order_only_among_alternatives() {
        Python::attach(|py| {
            let list = |element| Schema::list(SeqShape::homogeneous(element));
            // A list declared before a tag, which an order reads first.
            let record = Schema::record(
                vec![
                    field("a", list(Schema::Int), true),
                    field("t", Schema::Int, true),
                ],
                Openness::Closed,
            );
            let Schema::KeyedMap { fields, .. } = &record else {
                panic!("a record is a keyed map");
            };
            let at = fields.as_ptr() as usize;
            // The second definition is a union reaching itself, which the walk
            // enters once marked.
            let defs = [
                record.clone(),
                Schema::Union(vec![record.clone(), list(Schema::Ref(DefIx::new(1)))].into()),
            ];
            let reading = |schema: &Schema| {
                let index = build_index(py, schema, &defs, &[]);
                let plan = index.records.get(&at).expect("the record's plan");
                (plan.ordered, plan.ahead.to_vec())
            };
            let union = |member: Schema| Schema::Union(vec![member, Schema::NoneType].into());
            let clause = |key, value| MapClause { key, value };
            let both = |schema: Schema| Schema::Intersection(vec![schema, Schema::ANYTHING].into());
            let reference = || Schema::Ref(DefIx::new(0));
            let set = |schema: Schema| Schema::Coll {
                container: CollKind::FrozenSet,
                element: Arc::new(schema),
            };
            let refined = |schema: Schema| Schema::Refine {
                base: Arc::new(schema),
                constraints: Vec::new().into(),
            };
            let attributes = |schema: Schema| Schema::AttrRecord {
                fields: vec![valgebra_core::Attribute {
                    name: "r".into(),
                    schema,
                }]
                .into(),
            };
            let pair = |schema: Schema| Schema::tuple(SeqShape::fixed([schema, Schema::Int]));
            let holding =
                |schema: Schema| Schema::record(vec![field("r", schema, true)], Openness::Closed);
            let among = [
                union(record.clone()),
                Schema::Complement(Arc::new(record.clone())),
                Schema::keyed_map(
                    vec![],
                    vec![
                        clause(Schema::Str, record.clone()),
                        clause(Schema::Int, Schema::Int),
                    ],
                ),
                union(holding(record.clone())),
                union(list(record.clone())),
                union(both(record.clone())),
                union(reference()),
                holding(union(reference())),
                union(set(record.clone())),
                union(refined(record.clone())),
                union(attributes(record.clone())),
                union(pair(record.clone())),
                Schema::Ref(DefIx::new(1)),
            ];
            for schema in &among {
                assert_eq!(reading(schema), (true, vec![1, 0]), "{schema:?}");
            }
            let alone = [
                record.clone(),
                holding(record.clone()),
                list(record.clone()),
                both(record.clone()),
                Schema::keyed_map(vec![], vec![clause(Schema::Str, record.clone())]),
                reference(),
                set(record.clone()),
                refined(record.clone()),
                attributes(record.clone()),
                pair(record.clone()),
            ];
            for schema in &alone {
                assert_eq!(reading(schema), (false, vec![1]), "{schema:?}");
            }
        });
    }
}

// THEORY: numbers-are-one-sorted-list
/// A union of ranges of numbers is held as the sorted list of disjoint ranges they admit,
/// whatever their order, and a number is looked up where a range at a time admits it: over
/// every union of three ranges with ends in a small band, one that ends before it starts
/// among them, and over floats with each end open or closed.
#[test]
fn a_union_of_ranges_is_one_sorted_list() {
    let order = |op, number| FloatTest::Order(op, number);
    let ends: Vec<(i64, i64)> = (0..7).flat_map(|a| (0..7).map(move |b| (a, b))).collect();
    let probes = -1..9_i64;
    for (at, first) in ends.iter().enumerate() {
        for (by, second) in ends.iter().enumerate() {
            let third = ends[(at * 5 + by * 3) % ends.len()];
            let ranges = [*first, *second, third];
            let ints = Leaf::gathered(ranges.map(|(a, b)| Leaf::Ints(a, b)).into());
            // Each range of floats is open at an end its place in the draw names.
            let float = |place: usize, (a, b): (i64, i64)| {
                let (a, b) = (
                    f64::from(i32::try_from(a).unwrap()),
                    f64::from(i32::try_from(b).unwrap()),
                );
                let least = if (at + place).is_multiple_of(2) {
                    CompareOp::Gt
                } else {
                    CompareOp::Ge
                };
                let most = if (by + place).is_multiple_of(3) {
                    CompareOp::Lt
                } else {
                    CompareOp::Le
                };
                Leaf::Floats([order(least, a), order(most, b)].into())
            };
            let each: Vec<Leaf> = (0..3).map(|place| float(place, ranges[place])).collect();
            let floats = Leaf::gathered(each.clone());
            assert!(ints.len() < 2 && floats.len() < 2, "{ranges:?} is one part");
            for probe in probes.clone() {
                let number = Number::Int(probe);
                let one = ranges.iter().any(|(a, b)| (*a..=*b).contains(&probe));
                let all = ints.iter().any(|leaf| leaf.holds(Exact::Int, number));
                assert_eq!(all, one, "{probe} in {ranges:?}");
                let whole = f64::from(i32::try_from(probe).unwrap());
                for number in [
                    whole,
                    whole.next_up(),
                    whole.next_down(),
                    whole + 0.5,
                    f64::NAN,
                ] {
                    let number = Number::Float(number);
                    let one = each.iter().any(|leaf| leaf.holds(Exact::Float, number));
                    let all = floats.iter().any(|leaf| leaf.holds(Exact::Float, number));
                    assert_eq!(all, one, "{ranges:?} drawn at {at}, {by}");
                }
            }
        }
    }
}

/// Two ranges of integers with none between them are one, to the last word a machine
/// integer holds, one range alone is the range it was, and what is no range is left a part.
#[test]
fn ranges_that_touch_are_one() {
    let gathered = |ranges: &[(i64, i64)]| {
        Leaf::gathered(ranges.iter().map(|(a, b)| Leaf::Ints(*a, *b)).collect())
    };
    assert!(matches!(
        gathered(&[(4, 6), (1, 3)])[..],
        [Leaf::Ints(1, 6)]
    ));
    assert!(matches!(
        gathered(&[(3, i64::MAX), (i64::MAX, i64::MAX)])[..],
        [Leaf::Ints(3, i64::MAX)]
    ));
    assert!(matches!(gathered(&[(2, 1), (4, 3)])[..], []));
    let [Leaf::IntSpans(spans)] = &gathered(&[(5, 6), (1, 3), (2, 2)])[..] else {
        unreachable!("two ranges apart");
    };
    assert_eq!(spans[..], [(1, 3), (5, 6)]);
    let float = |op, number| Leaf::Floats([FloatTest::Order(op, number)].into());
    let floats = |parts: Vec<Leaf>| Leaf::gathered(parts);
    let past = floats(vec![
        float(CompareOp::Gt, f64::INFINITY),
        float(CompareOp::Lt, f64::NEG_INFINITY),
    ]);
    assert!(past.is_empty(), "no float is past an infinity");
    let ends = floats(vec![
        float(CompareOp::Lt, f64::INFINITY),
        float(CompareOp::Gt, f64::NEG_INFINITY),
    ]);
    let admits = |number| {
        ends.iter()
            .any(|leaf| leaf.holds(Exact::Float, Number::Float(number)))
    };
    assert!(admits(f64::INFINITY) && admits(f64::NEG_INFINITY) && admits(0.0) && !admits(f64::NAN));
    assert!(matches!(ends[..], [Leaf::Floats(_)]), "one range");
    // Two that share an end are one.
    let between = |least, most| {
        let order = |op, number| FloatTest::Order(op, number);
        Leaf::Floats([order(CompareOp::Ge, least), order(CompareOp::Le, most)].into())
    };
    let shared = floats(vec![between(1.0, 2.0), between(0.0, 1.0)]);
    assert!(matches!(shared[..], [Leaf::Floats(_)]), "one range");
    // An infinity is a number a closed end holds.
    let point = floats(vec![
        between(f64::INFINITY, f64::INFINITY),
        between(0.0, 1.0),
    ]);
    let [Leaf::FloatSpans(spans)] = &point[..] else {
        unreachable!("two ranges apart");
    };
    assert_eq!(spans.len(), 2);
    // A step is no range, and stands beside the list of them.
    let step = || Leaf::Floats([FloatTest::Step(2.0)].into());
    let beside = floats(vec![
        float(CompareOp::Ge, 5.0),
        step(),
        float(CompareOp::Le, 1.0),
    ]);
    assert!(matches!(beside[..], [Leaf::Floats(_), Leaf::FloatSpans(_)]));
    let alone = floats(vec![float(CompareOp::Ge, 5.0), step()]);
    let [Leaf::Floats(bound), Leaf::Floats(_)] = &alone[..] else {
        unreachable!("a range and a step");
    };
    let one = "one range alone is itself, where it stood";
    assert!(matches!(bound[..], [FloatTest::Order(..)]), "{one}");
    // A union's ranges are gathered, and a meet's are not.
    let parts = [Leaf::Ints(1, 3), Leaf::Ints(5, 6)];
    let union = Leaf::joined(&parts, Exact::Int, true);
    assert!(matches!(union, Leaf::IntSpans(_)));
    let meet = Leaf::joined(&parts, Exact::Int, false);
    assert!(matches!(meet, Leaf::All(_)));
}
