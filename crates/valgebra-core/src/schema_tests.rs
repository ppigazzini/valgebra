use std::sync::Arc;

use crate::ir::Polarity;

use super::*;
use std::cell::Cell;

/// One representative of every `Schema` variant, each carrying a child where
/// the variant can hold one.
///
/// The traversal and the functor are held to each other over this list, so a
/// variant missing here is a variant the agreement is not checked for.
/// `tests/test_node_matrix.py` reads the variant list out of the IR and fails
/// when one carries no row, which is what stops this list going stale.
fn every_variant() -> Vec<Schema> {
    let field = |name: &str| Field {
        name: name.into(),
        schema: Schema::Int,
        required: true,
    };
    let attribute = |name: &str| Attribute {
        name: name.into(),
        schema: Schema::Int,
    };
    vec![
        Schema::ANYTHING,
        Schema::Nothing,
        Schema::NoneType,
        Schema::Bool,
        Schema::Int,
        Schema::Float,
        Schema::Str,
        Schema::Bytes,
        Schema::Literal(ConstIx::new(0)),
        Schema::Instance(ClassIx::new(0)),
        Schema::Ref(DefIx::new(0)),
        Schema::SelfRef(0),
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Str])),
        Schema::list(SeqShape::prefix_tail([Schema::Int], Schema::Str)),
        Schema::list(SeqShape::fixed([])),
        Schema::set(Schema::Int),
        Schema::frozen_set(Schema::Int),
        Schema::Complement(Arc::new(Schema::Int)),
        Schema::Union(vec![Schema::Int, Schema::Str].into()),
        Schema::Intersection(vec![Schema::Int, Schema::Str].into()),
        Schema::record(vec![field("a")], Openness::Open),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }),
        Schema::AttrRecord {
            fields: vec![attribute("a")].into(),
        },
        Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::MinLen(1)].into(),
        },
    ]
}

/// `patterns` reads every pattern a tree holds, under every constructor that
/// holds a schema, and hands each back where the tree holds it.
#[test]
fn patterns_are_read_from_every_node_that_holds_one() {
    let refined = |pattern: &str| {
        Schema::refine(
            Schema::Str,
            vec![Constraint::Regex(pattern.to_owned()), Constraint::MinLen(1)],
        )
    };
    let tree = Schema::Union(
        vec![
            refined("a"),
            Schema::Complement(Arc::new(refined("b"))),
            Schema::set(refined("c")),
            Schema::Intersection(vec![refined("d"), Schema::Ref(DefIx::new(0))].into()),
        ]
        .into(),
    );
    let mut found = tree.patterns();
    found.sort_unstable();
    assert_eq!(found, ["a", "b", "c", "d"]);
    assert_eq!(Schema::Str.patterns(), Vec::<&str>::new());
    // The walk that measures a tree finds one at its root, in a node below
    // it, or nowhere.
    let holds = |schema: &Schema| !schema.patterns().is_empty();
    assert!(holds(&tree));
    assert!(holds(&refined("a")));
    assert!(!holds(&Schema::refine(
        Schema::Str,
        vec![Constraint::MinLen(1)]
    )));
    assert!(!holds(&Schema::set(Schema::Str)));
    let held = refined("e");
    let Schema::Refine { constraints, .. } = &held else {
        panic!("a refinement");
    };
    let text = constraints
        .iter()
        .find_map(|constraint| match constraint {
            Constraint::Regex(text) => Some(text),
            _ => None,
        })
        .expect("the pattern");
    assert_eq!(
        held.patterns()[0].as_ptr(),
        text.as_ptr(),
        "the tree's own text"
    );
}

/// `node_count` sizes the whole tree, and the binding's schema-size limit is
/// the only consumer: an undercount admits a schema past the cap. Each arm
/// carries a distinct total so a wrong operator cannot coincide with a right
/// answer.
#[test]
fn node_count_totals_every_arm() {
    assert_eq!(Schema::Int.node_count(), 1);
    assert_eq!(Schema::Ref(DefIx::new(0)).node_count(), 1);
    assert_eq!(Schema::Complement(Arc::new(Schema::Int)).node_count(), 2);
    assert_eq!(Schema::set(Schema::Str).node_count(), 2);
    assert_eq!(Schema::frozen_set(Schema::Str).node_count(), 2);
    // Union counts every member, not the deepest: three members, not one.
    assert_eq!(
        Schema::Union(vec![Schema::Int, Schema::Str, Schema::Bytes].into()).node_count(),
        4
    );
    assert_eq!(
        Schema::Intersection(vec![Schema::Int, Schema::Complement(Arc::new(Schema::Str))].into())
            .node_count(),
        4
    );
    // A constraint is a node: base + one per constraint.
    assert_eq!(
        Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: vec![Constraint::MinLen(1), Constraint::MaxLen(9)].into(),
        }
        .node_count(),
        4
    );
    // The regex constructor is not itself a node; its element subtree is.
    assert_eq!(
        Schema::list(SeqShape::homogeneous(Schema::Complement(Arc::new(
            Schema::Int
        ))))
        .node_count(),
        3
    );
    assert_eq!(
        Schema::list(SeqShape::fixed([Schema::Int, Schema::Str])).node_count(),
        3
    );
    assert_eq!(Schema::list(SeqShape::fixed([])).node_count(), 1);
    // A keyed map counts declared fields and both halves of every default.
    // Distinct field and default totals so neither the sum of the two nor
    // its factors coincide with a wrong operator.
    assert_eq!(
        Schema::KeyedMap {
            fields: vec![
                Field {
                    name: "a".into(),
                    schema: Schema::Complement(Arc::new(Schema::Int)),
                    required: true,
                },
                Field {
                    name: "b".into(),
                    schema: Schema::Str,
                    required: false,
                },
            ]
            .into(),
            defaults: vec![
                MapClause {
                    key: Schema::Str,
                    value: Schema::Bytes,
                },
                MapClause {
                    key: Schema::Int,
                    value: Schema::Complement(Arc::new(Schema::Str))
                },
            ]
            .into(),
        }
        .node_count(),
        // 1 map + (2 + 1) fields + (2 + 3) defaults
        9
    );
    assert_eq!(
        Schema::AttrRecord {
            fields: vec![
                Attribute {
                    name: "a".into(),
                    schema: Schema::Int,
                },
                Attribute {
                    name: "b".into(),
                    schema: Schema::Str,
                },
            ]
            .into(),
        }
        .node_count(),
        3
    );
}

/// `depth` bounds the native stack every recursive walk descends, so each
/// structural arm must add exactly one level. The scalar and combinator arms
/// are covered above; these are the container arms.
#[test]
fn depth_descends_every_container_arm() {
    assert_eq!(Schema::set(Schema::Int).depth(), 2);
    assert_eq!(Schema::frozen_set(Schema::Int).depth(), 2);
    // A sequence is one level, whichever shape it holds: the elements sit
    // directly in the shape, so reaching one is a single descent.
    assert_eq!(Schema::list(SeqShape::fixed([])).depth(), 1);
    assert_eq!(Schema::list(SeqShape::fixed([Schema::Int])).depth(), 2);
    assert_eq!(Schema::list(SeqShape::homogeneous(Schema::Int)).depth(), 2);
    assert_eq!(
        Schema::list(SeqShape::prefix_tail([Schema::Int], Schema::Str)).depth(),
        2
    );
    // The max over the elements, not the sum: a deeper element decides.
    assert_eq!(
        Schema::list(SeqShape::fixed([
            Schema::Int,
            Schema::Complement(Arc::new(Schema::Str))
        ]))
        .depth(),
        3
    );
    assert_eq!(
        Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: vec![].into()
        }
        .depth(),
        2
    );
    assert_eq!(
        Schema::KeyedMap {
            fields: vec![Field {
                name: "a".into(),
                schema: Schema::Complement(Arc::new(Schema::Int)),
                required: true,
            }]
            .into(),
            defaults: vec![].into(),
        }
        .depth(),
        3
    );
    assert_eq!(
        Schema::AttrRecord {
            fields: vec![Attribute {
                name: "a".into(),
                schema: Schema::Int,
            }]
            .into(),
        }
        .depth(),
        2
    );
}

/// The interning table of a pool appended after `by` others: every slot moves
/// along by `by`, over more slots than any row here names.
fn moved_by(by: usize) -> Vec<usize> {
    (0..32).map(|slot| slot + by).collect()
}

/// Combining two schemas interns one constant pool into the other, so the
/// right operand's pooled indices move to the slots the table gives them. A
/// constraint that fails to move resolves to the WRONG pooled constant and
/// silently compares against the wrong value; a length bound is not a pool
/// index and must not move.
#[test]
fn reindexed_remaps_pooled_constraint_operands_only() {
    let refined = Schema::refine(
        Schema::Int,
        vec![
            Constraint::Ge(OperandIx::new(1)),
            Constraint::Gt(OperandIx::new(2)),
            Constraint::Le(OperandIx::new(3)),
            Constraint::Lt(OperandIx::new(4)),
            Constraint::MultipleOf(OperandIx::new(5)),
            Constraint::Predicate(PredIx::new(8)),
            Constraint::MinLen(6),
            Constraint::MaxLen(7),
        ],
    );
    let Schema::Refine { constraints, .. } = refined.reindexed(&moved_by(10), DefShift::new(0))
    else {
        panic!("reindexed a Refine into a non-Refine");
    };
    // In the order `Schema::refine` gives, which a table that keeps the order
    // keeps.
    assert_eq!(
        constraints.to_vec(),
        vec![
            Constraint::Ge(OperandIx::new(11)),
            Constraint::Gt(OperandIx::new(12)),
            Constraint::Le(OperandIx::new(13)),
            Constraint::Lt(OperandIx::new(14)),
            // Length bounds are counts, not pool indices: unmoved.
            Constraint::MinLen(6),
            Constraint::MaxLen(7),
            Constraint::MultipleOf(OperandIx::new(15)),
            // A pooled predicate operand moves like the numeric bounds.
            Constraint::Predicate(PredIx::new(18)),
        ]
    );
    // Pooled leaves move through the table; definition refs by the offset.
    assert_eq!(
        Schema::Literal(ConstIx::new(1)).reindexed(&moved_by(10), DefShift::new(3)),
        Schema::Literal(ConstIx::new(11))
    );
    assert_eq!(
        Schema::Instance(ClassIx::new(1)).reindexed(&moved_by(10), DefShift::new(3)),
        Schema::Instance(ClassIx::new(11))
    );
    assert_eq!(
        Schema::Ref(DefIx::new(1)).reindexed(&moved_by(10), DefShift::new(3)),
        Schema::Ref(DefIx::new(4))
    );
    // An attribute record has no index of its own; its fields carry theirs.
    let record = Schema::AttrRecord {
        fields: vec![Attribute {
            name: "a".into(),
            schema: Schema::Literal(ConstIx::new(2)),
        }]
        .into(),
    };
    let Schema::AttrRecord { fields } = record.reindexed(&moved_by(10), DefShift::new(3)) else {
        panic!("reindexed an attribute record into another variant");
    };
    assert_eq!(fields[0].schema, Schema::Literal(ConstIx::new(12)));
}

/// A recursive body is well-formed only if every self-reference sits under a
/// structural constructor; the algebraic combinators pass `guarded` through,
/// so a reference under only a complement or a refinement is UNGUARDED. If
/// this check misses one, an unguarded fixpoint is admitted and membership
/// stops being decidable.
#[test]
fn occurs_unguarded_sees_through_the_algebraic_combinators() {
    // Bare: unguarded.
    assert!(Schema::Ref(DefIx::new(0)).occurs_unguarded(DefIx::new(0), Guarded::No));
    assert!(!Schema::Ref(DefIx::new(1)).occurs_unguarded(DefIx::new(0), Guarded::No));
    // Complement and Refine do NOT guard: the reference stays exposed.
    assert!(
        Schema::Complement(Arc::new(Schema::Ref(DefIx::new(0))))
            .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
    assert!(
        Schema::Refine {
            base: Arc::new(Schema::Ref(DefIx::new(0))),
            constraints: vec![Constraint::MinLen(1)].into(),
        }
        .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
    assert!(
        Schema::Union(vec![Schema::Int, Schema::Ref(DefIx::new(0))].into())
            .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
    assert!(
        Schema::Intersection(vec![Schema::Int, Schema::Ref(DefIx::new(0))].into())
            .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
    // Nested combinators still pass it through.
    assert!(
        Schema::Complement(Arc::new(Schema::Union(
            vec![Schema::Int, Schema::Ref(DefIx::new(0))].into()
        )))
        .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
    // Structural constructors guard.
    assert!(!Schema::set(Schema::Ref(DefIx::new(0))).occurs_unguarded(DefIx::new(0), Guarded::No));
    assert!(
        !Schema::frozen_set(Schema::Ref(DefIx::new(0)))
            .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
    assert!(
        !Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0))))
            .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
    // A guarded reference under a combinator is still guarded.
    assert!(
        !Schema::Complement(Arc::new(Schema::set(Schema::Ref(DefIx::new(0)))))
            .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
}

/// The element schema of a homogeneous (`[T, ...]`) sequence node.
fn homogeneous_elem(schema: &Schema) -> &Schema {
    match schema {
        Schema::Seq { shape, .. } => shape.tail.as_deref().expect("homogeneous tail"),
        _ => panic!("not a sequence: {schema:?}"),
    }
}

#[test]
fn violation_renders_root_message() {
    let v = Violation {
        code: "int_type",
        path: Vec::new(),
        expected: "int".to_owned(),
        value_summary: "'x'".to_owned(),
    };
    assert_eq!(v.location(), "");
    assert_eq!(v.to_string(), "expected int, got 'x' [int_type]");
}

#[test]
fn violation_renders_nested_location() {
    let v = Violation {
        code: "string_type",
        path: vec![PathSegment::Key("name".into()), PathSegment::Index(2)],
        expected: "str".to_owned(),
        value_summary: "5".to_owned(),
    };
    assert_eq!(v.location(), "name[2]");
    assert!(v.to_string().starts_with("at name[2]: expected str"));
}

#[test]
fn labels_and_codes_for_every_variant() {
    let cases = [
        (Schema::ANYTHING, "anything", "anything"),
        (Schema::Nothing, "nothing", "no_match"),
        (Schema::NoneType, "None", "none_type"),
        (Schema::Bool, "bool", "bool_type"),
        (Schema::Int, "int", "int_type"),
        (Schema::Float, "float", "float_type"),
        (Schema::Str, "str", "string_type"),
        (Schema::Bytes, "bytes", "bytes_type"),
        (Schema::Literal(ConstIx::new(0)), "literal", "literal_error"),
        (
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            "list",
            "list_type",
        ),
        (
            Schema::tuple(SeqShape::fixed([Schema::Int])),
            "tuple",
            "tuple_type",
        ),
        (Schema::set(Schema::Int), "set", "set_type"),
        (
            Schema::mapping(MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }),
            "dict",
            "dict_type",
        ),
        (
            Schema::record(
                vec![Field {
                    name: "k".into(),
                    schema: Schema::Int,
                    required: true,
                }],
                Openness::Closed,
            ),
            "dict",
            "dict_type",
        ),
    ];
    for (schema, expected, code) in cases {
        assert_eq!(schema.expected(), expected, "expected for {schema:?}");
        assert_eq!(schema.error_code(), code, "code for {schema:?}");
    }
}

#[test]
fn location_renders_keys_indices_and_their_mix() {
    let key_only = Violation {
        code: "x",
        path: vec![PathSegment::Key("a".into()), PathSegment::Key("b".into())],
        expected: String::new(),
        value_summary: String::new(),
    };
    assert_eq!(key_only.location(), "a.b");

    let index_only = Violation {
        code: "x",
        path: vec![PathSegment::Index(0), PathSegment::Index(3)],
        expected: String::new(),
        value_summary: String::new(),
    };
    assert_eq!(index_only.location(), "[0][3]");

    let mixed = Violation {
        code: "x",
        path: vec![
            PathSegment::Key("items".into()),
            PathSegment::Index(2),
            PathSegment::Key("id".into()),
        ],
        expected: "int".to_owned(),
        value_summary: "'x'".to_owned(),
    };
    assert_eq!(mixed.location(), "items[2].id");
    assert_eq!(
        mixed.to_string(),
        "at items[2].id: expected int, got 'x' [x]"
    );
}

/// A place inside a key is written after the key and `, key`, apart from the
/// same place in the key's value, which follows the key directly.
#[test]
fn a_place_inside_a_key_is_written_after_the_key() {
    let at = |path: Vec<PathSegment>| {
        Violation {
            code: "x",
            path,
            expected: String::new(),
            value_summary: String::new(),
        }
        .location()
    };
    let key = || PathSegment::Key("('x',)".into());
    assert_eq!(
        at(vec![key(), PathSegment::Entered, PathSegment::Index(0)]),
        "('x',), key[0]"
    );
    assert_eq!(at(vec![key(), PathSegment::Index(0)]), "('x',)[0]");
    // A key holding a space is a subscript, so its text never reads as the
    // place it is entered at.
    let spaced = vec![
        PathSegment::Key("m".into()),
        PathSegment::Key("(1, 'z')".into()),
        PathSegment::Entered,
        PathSegment::Key("y".into()),
    ];
    assert_eq!(at(spaced.clone()), "m[\"(1, 'z')\"], key.y");
    assert_eq!(
        at(vec![PathSegment::Key("a, key[0]".into())]),
        "['a, key[0]']"
    );
    // The mark is no level of the value: the path goes three deep.
    assert_eq!(PathSegment::steps(&spaced), 3);
}

/// A key that is not a bare name is written as a subscript of its quoted text.
///
/// Bare, the key `"a.b"` would read as the path `a` then `b`, `"[0]"` as the
/// index 0, the empty key as nothing at all, and a key holding a newline would
/// break the one-line message across two. Each row is a path that would
/// collide with another, or leave its line, written bare, and the spelling it
/// has.
#[test]
fn a_key_that_is_not_a_bare_name_is_quoted_in_the_location() {
    let at = |path: Vec<PathSegment>| {
        Violation {
            code: "x",
            path,
            expected: String::new(),
            value_summary: String::new(),
        }
        .location()
    };
    let key = |text: &str| PathSegment::Key(text.into());
    assert_eq!(at(vec![key("a"), key("b")]), "a.b");
    assert_eq!(at(vec![key("a.b")]), "['a.b']");
    assert_eq!(at(vec![key("[0]")]), "['[0]']");
    assert_eq!(at(vec![PathSegment::Index(0)]), "[0]");
    assert_eq!(at(vec![key("")]), "['']");
    assert_eq!(at(vec![key("a b")]), "['a b']");
    assert_eq!(at(vec![key("a\nb")]), "['a\\nb']");
    assert_eq!(at(vec![key("x"), key("a.b"), key("y")]), "x['a.b'].y");
    assert_eq!(at(vec![key("a]"), PathSegment::IntKey(3)]), "['a]'][3]");
    // A name is any text without the grammar's own characters, and stays bare.
    assert_eq!(at(vec![key("user-id"), key("é")]), "user-id.é");
}

/// A key past the summary's bound is written as its head, quoted, and `...` where
/// the quote would close; one at the bound is written whole, bare or quoted.
#[test]
fn a_key_past_the_summary_bound_is_cut_in_the_location() {
    use crate::SUMMARY_CHARS;
    let at = |path| {
        Violation {
            code: "x",
            path,
            expected: String::new(),
            value_summary: String::new(),
        }
        .location()
    };
    let key = |text: &str| PathSegment::Key(text.into());
    let at_the_bound = "k".repeat(SUMMARY_CHARS);
    assert_eq!(
        at(vec![key("a"), key(&at_the_bound)]),
        format!("a.{at_the_bound}")
    );
    let past = format!("{at_the_bound}k");
    assert_eq!(
        at(vec![key("a"), key(&past), PathSegment::Index(0)]),
        format!("a['{at_the_bound}...][0]")
    );
    // Characters, not bytes: eighty two-byte characters are written whole.
    let wide = "é".repeat(SUMMARY_CHARS);
    assert_eq!(at(vec![key(&wide)]), wide);
    assert_eq!(at(vec![key(&format!("{wide}é"))]), format!("['{wide}...]"));
    // The quote is chosen over the head, and the head is escaped.
    let ks = "k".repeat(SUMMARY_CHARS);
    assert_eq!(
        at(vec![key(&format!("it's\n{ks}"))]),
        format!("[\"it's\\n{}...]", &ks[5..])
    );
}

/// `quoted` spells text as a Python string literal reading back as the text.
#[test]
fn quoted_text_is_a_python_literal_of_itself() {
    for (text, literal) in [
        ("", "''"),
        ("a.b", "'a.b'"),
        ("it's", "\"it's\""),
        ("'\"", "'\\'\"'"),
        ("\\d+", "'\\\\d+'"),
        ("a\tb\rc\nd", "'a\\tb\\rc\\nd'"),
        ("\u{0}\u{7f}", "'\\x00\\x7f'"),
        ("\u{a0} \u{2028}", "'\\xa0 \\u2028'"),
        ("é", "'é'"),
    ] {
        assert_eq!(quoted(text), literal, "{text:?}");
    }
}

#[test]
fn mapping_and_record_share_the_dict_label() {
    let mapping = Schema::mapping(MapClause {
        key: Schema::Str,
        value: Schema::Int,
    });
    let record = Schema::record(Vec::new(), Openness::Closed);
    assert_eq!(mapping.expected(), record.expected());
    assert_eq!(mapping.error_code(), record.error_code());
}

/// Whether a record-shaped keyed map admits undeclared keys (has a default).
fn record_is_open(schema: &Schema) -> bool {
    match schema {
        Schema::KeyedMap { defaults, .. } => !defaults.is_empty(),
        _ => panic!("not a keyed map: {schema:?}"),
    }
}

#[test]
fn with_records_open_flips_every_record_in_the_tree() {
    let record = Schema::record(
        vec![Field {
            name: "k".into(),
            schema: Schema::Int,
            required: true,
        }],
        Openness::Closed,
    );
    let schema = Schema::list(SeqShape::homogeneous(record));
    let opened = schema.with_records_open(Openness::Open);
    assert!(record_is_open(homogeneous_elem(&opened)));
    // strict flips it back.
    let closed = schema
        .with_records_open(Openness::Open)
        .with_records_open(Openness::Closed);
    assert!(!record_is_open(homogeneous_elem(&closed)));
}

// THEORY: open-and-close-read-the-region
/// A clause belongs to the tree as a field does, and the record a mapping maps
/// a key to is opened and closed with the rest.
///
/// The transform rewrote each keyed map's own clause list and descended into
/// its fields, and stopped there: `dict[str, {"k": int}]` opened freed the keys
/// beside `str` and left the record every `str` key maps to closed.
#[test]
fn with_records_open_reaches_the_record_a_clause_maps_to() {
    let record = Schema::record(
        vec![Field {
            name: "k".into(),
            schema: Schema::Int,
            required: true,
        }],
        Openness::Closed,
    );
    let mapping = Schema::mapping(MapClause {
        key: Schema::Str,
        value: record,
    });
    let mapped_to = |schema: &Schema| match schema {
        Schema::KeyedMap { defaults, .. } => defaults
            .iter()
            .find(|clause| clause.key == Schema::Str)
            .map(|clause| clause.value.clone())
            .expect("the str clause stays"),
        _ => panic!("a mapping opens to a mapping: {schema:?}"),
    };
    let opened = mapping.with_records_open(Openness::Open);
    assert!(record_is_open(&mapped_to(&opened)));
    let closed = opened.with_records_open(Openness::Closed);
    assert!(!record_is_open(&mapped_to(&closed)));
}

// THEORY: open-and-close-read-the-region
/// `close` after `open` is **not** `close`, and the projections say so.
///
/// Two closed records, `{"a"?: anything}` and `{}`, are two sets: the first
/// admits a dict carrying `a`, the second admits the empty dict alone. Both
/// open to every dict, because an optional name admitting everything says what
/// the catch-all an opening writes already says -- so `open` is not injective
/// there, and no operator on sets can recover which of the two it was handed.
///
/// The round trip holds wherever the opened term keeps its declared names,
/// which is everywhere but here, so a page promising it outright promises more
/// than the operators give. The value below is the one a law over drawn terms
/// finds, and it is the whole of the exception.
#[test]
fn closing_an_opened_record_is_not_closing_the_record() {
    let optional = |schema| {
        vec![Field {
            name: "a".into(),
            schema,
            required: false,
        }]
    };
    let free = Schema::record(optional(Schema::ANYTHING), Openness::Closed);
    let empty_closed = Schema::record(Vec::new(), Openness::Closed);
    assert_ne!(free, empty_closed);

    // Closing it is the identity: it is closed, and closing moves one region.
    assert_eq!(free.with_records_open(Openness::Closed), free);
    // Closing it *after* opening it is the empty closed record, which is the
    // price of `close` being a function of the set rather than of the term.
    let round_trip = free
        .with_records_open(Openness::Open)
        .with_records_open(Openness::Closed);
    assert_eq!(round_trip, empty_closed);

    // And the same asked of the *sets*, since two terms being unequal is not
    // yet a claim that they admit different values -- which is the whole of
    // what makes this a loss rather than a respelling.
    assert!(!free.is_equivalent(&empty_closed));
    assert!(round_trip.is_equivalent(&empty_closed));
}

// THEORY: no-negative-clause-component
/// Opening reads the labels on the semantic `dom`, which is what keeps two
/// spellings of one record from opening apart.
///
/// A field that gives its key exactly what the record already gives every key
/// it does not name adds nothing, so two records differing only in such a
/// field are one record -- and unless it is dropped they open to different
/// ones. `{"a?": nothing}` and `{}` admit the empty dict alone; opened, both
/// must admit every dict.
#[test]
fn opening_drops_a_field_the_record_already_said() {
    let optional = |schema| {
        vec![Field {
            name: "a".into(),
            schema,
            required: false,
        }]
    };
    let empty_closed = Schema::record(Vec::new(), Openness::Closed);
    let redundant = Schema::record(optional(Schema::Nothing), Openness::Closed);
    assert_eq!(
        redundant.with_records_open(Openness::Open),
        empty_closed.with_records_open(Openness::Open)
    );

    // The dual: an open record's catch-all already frees every unnamed key,
    // which is what an optional field admitting everything says, so closing
    // it gives the empty closed record rather than one naming a free key.
    let free = Schema::record(optional(Schema::ANYTHING), Openness::Open);
    assert_eq!(free.with_records_open(Openness::Closed), empty_closed);

    // A *typed* catch-all has not said what a free field says: it frees the
    // keys of one type, and the field frees one key whatever its type. Closing
    // keeps both, and the field is what the guard above is about: the clause
    // claims its own region and says nothing of the key the field names.
    let typed_catch_all = Schema::keyed_map(
        optional(Schema::ANYTHING),
        vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }],
    );
    assert_eq!(
        typed_catch_all.with_records_open(Openness::Closed),
        Schema::keyed_map(
            optional(Schema::ANYTHING),
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        )
    );

    // A field that says something is kept, whether by its type or by being
    // required at all.
    let typed = Schema::record(optional(Schema::Int), Openness::Closed);
    assert_ne!(
        typed.with_records_open(Openness::Open),
        empty_closed.with_records_open(Openness::Open)
    );
    let demanded = Schema::record(
        vec![Field {
            name: "a".into(),
            schema: Schema::Nothing,
            required: true,
        }],
        Openness::Closed,
    );
    assert_ne!(
        demanded.with_records_open(Openness::Open),
        empty_closed.with_records_open(Openness::Open)
    );
}

/// The operators are idempotent as terms, not only as sets: a name the
/// rewritten clauses say is dropped in the rewrite, where a second pass would
/// drop it.
///
/// Closed, `{"b?": anything}` says something of `b`; opened, the catch-all
/// frees `b` too, so the field is said twice. Kept by the first opening and
/// judged by the second, it parted `open` from `open` twice by `==`.
#[test]
fn the_projections_are_idempotent_as_terms() {
    let required = Field {
        name: "a".into(),
        schema: Schema::Int,
        required: true,
    };
    let free = Field {
        name: "b".into(),
        schema: Schema::ANYTHING,
        required: false,
    };
    let closed = Schema::record(vec![required.clone(), free], Openness::Closed);
    let opened = closed.with_records_open(Openness::Open);
    assert_eq!(
        opened,
        Schema::record(vec![required.clone()], Openness::Open)
    );
    assert_eq!(opened.with_records_open(Openness::Open), opened);
    let shut = opened.with_records_open(Openness::Closed);
    assert_eq!(shut, Schema::record(vec![required], Openness::Closed));
    assert_eq!(shut.with_records_open(Openness::Closed), shut);
    assert_eq!(closed.with_records_open(Openness::Closed), closed);
}

/// Whether a name survives `open` or `close` turns on that name alone.
///
/// The name and the clauses are both read as they stand once their own
/// records are opened, and one test decides whether the node is rebuilt and
/// which names it keeps. Each shape below is a pair of records admitting the
/// same dicts that the operator parted while the two decisions read different
/// lists: a name beside another the record already says, a field only its own
/// records' opening empties, and a catch-all only its records' closing frees.
#[test]
fn a_name_survives_opening_by_what_it_says_alone() {
    let every_dict = Schema::record(Vec::new(), Openness::Open);
    let empty_dict = Schema::record(Vec::new(), Openness::Closed);
    // Every value and no value, each spelled so that only moving the records
    // inside it folds it to the atom it denotes.
    let every_value = Schema::union([every_dict.clone(), empty_dict.clone().complement()]);
    let no_value = Schema::meet([empty_dict.clone(), every_dict.complement()]);
    let optional = |name: &str, schema: &Schema| Field {
        name: name.into(),
        schema: schema.clone(),
        required: false,
    };

    let lone = Schema::record(vec![optional("b", &every_value)], Openness::Open);
    let beside = Schema::record(
        vec![
            optional("b", &every_value),
            optional("c", &Schema::ANYTHING),
        ],
        Openness::Open,
    );
    assert_eq!(lone.with_records_open(Openness::Closed), empty_dict);
    assert_eq!(beside.with_records_open(Openness::Closed), empty_dict);

    let emptied = Schema::record(vec![optional("b", &no_value)], Openness::Closed);
    assert_eq!(
        emptied.with_records_open(Openness::Open),
        empty_dict.with_records_open(Openness::Open)
    );

    let freed = |fields: Vec<Field>| {
        Schema::keyed_map(
            fields,
            vec![MapClause {
                key: Schema::ANYTHING,
                value: every_value.clone(),
            }],
        )
    };
    assert_eq!(
        freed(vec![optional("b", &Schema::ANYTHING)]).with_records_open(Openness::Closed),
        freed(Vec::new()).with_records_open(Openness::Closed)
    );
}

// THEORY: open-and-close-are-term-rewrites
/// One term has one reading, so the two neighbors close alike.
///
/// `{"a?": anything, ...}` and `dict[anything, anything]` admit exactly the
/// same dicts -- every one -- and the second **is** the term
/// `KeyedMap { fields: [], defaults: [top] }`, which is also what an open
/// record with no field is. One term, and an operator that reads a spelling has
/// to pick a reading for it -- keep a mapping's clauses, drop a record's -- so
/// one of the two neighbors closes to a different set from the other.
///
/// Reading openness as the default of the region no clause claims leaves
/// nothing to pick. `[top]` claims every key, so it *is* the unclaimed region's
/// default whichever way the term was written, and closing sends that region to
/// bottom in both. One term closes one way, whichever reading wrote it -- which
/// is not to say two terms for one set do: a meet of two open records closes
/// apart from the record of their fields.
#[test]
fn the_two_readings_of_one_term_close_to_one_set() {
    let free = Schema::record(
        vec![Field {
            name: "a".into(),
            schema: Schema::ANYTHING,
            required: false,
        }],
        Openness::Open,
    );
    let every_dict = Schema::mapping(MapClause::top());
    // One term, two readings.
    assert_eq!(Schema::record(Vec::new(), Openness::Open), every_dict);
    // And one answer, because the reading the operators take is the same one.
    assert_eq!(
        free.with_records_open(Openness::Closed),
        every_dict.with_records_open(Openness::Closed)
    );
    assert_eq!(
        every_dict.with_records_open(Openness::Closed),
        Schema::record(Vec::new(), Openness::Closed),
        "every key refused is the empty closed record"
    );
}

// THEORY: open-and-close-are-term-rewrites
/// Openness is the default of the region no clause claims.
///
/// A clause is a key-type region carrying its own default, so the operators
/// decide the keys the clauses leave over and nothing else. A record claims no
/// region, which is why opening one frees every key; a mapping claims one, so
/// opening it keeps that region and frees the rest.
#[test]
fn opening_a_mapping_frees_the_region_no_clause_claims() {
    let claimed = MapClause {
        key: Schema::Str,
        value: Schema::Int,
    };
    let mapping = Schema::mapping(claimed.clone());

    // Closed already: the `str` region is claimed and every other key-type is
    // refused, which is what the operator would write.
    assert_eq!(mapping.with_records_open(Openness::Closed), mapping);

    let Schema::KeyedMap { fields, defaults } = mapping.with_records_open(Openness::Open) else {
        panic!("a mapping opened into a non-map");
    };
    assert!(fields.is_empty(), "opening declares no name");
    assert_eq!(
        defaults.to_vec(),
        vec![
            claimed,
            MapClause {
                key: Schema::Complement(Arc::new(Schema::Str)),
                value: Schema::ANYTHING,
            },
        ],
        "the claimed region is kept and the rest is freed"
    );

    // And the two are inverse, on a mapping as on a record.
    assert_eq!(
        mapping
            .with_records_open(Openness::Open)
            .with_records_open(Openness::Closed),
        mapping
    );

    let empty_closed = Schema::record(Vec::new(), Openness::Closed);
    assert!(record_is_open(
        &empty_closed.with_records_open(Openness::Open)
    ));
}

// THEORY: no-negative-clause-component
/// What the constructors make canonical, and the one thing they do not.
///
/// A record is a quasi-constant function whose `dom(r)` is `{l | r(l) != z}`
/// for the default `z` [Cas23, Def. 2.2] -- **semantic**, so a label written
/// with the default as its type is not in the domain. A closed record gives
/// every key it does not name nothing at all, so `{"a?": nothing}` names a key
/// and says what the record already said: one domain, one record.
///
/// The constructors canonicalize the *order* -- the fields and the clauses are
/// sorted, so two terms differing only in how they were written are one term --
/// and they do not canonicalize the domain. That is deviation 3, and this is
/// its extent rather than its cost: `==` is the written form, and the two
/// spellings above are two terms and one set.
///
/// The domain is read where the paper's operators want it. `with_records_open`
/// drops a field the default already gives before it rewrites anything, which
/// is what keeps `open` a function of the set on this pair -- so the gap is in
/// the constructor and not in the operator.
#[test]
fn two_spellings_of_one_keyed_map_are_one_term() {
    let named = |name: &str, schema: Schema, required: bool| Field {
        name: name.into(),
        schema,
        required,
    };

    // The order is canonical, both ways round.
    assert_eq!(
        Schema::record(
            vec![named("a", Schema::Int, true), named("b", Schema::Str, true)],
            Openness::Closed
        ),
        Schema::record(
            vec![named("b", Schema::Str, true), named("a", Schema::Int, true)],
            Openness::Closed
        ),
        "two field lists differing only in order are one term"
    );
    let str_to_int = MapClause {
        key: Schema::Str,
        value: Schema::Int,
    };
    let int_to_str = MapClause {
        key: Schema::Int,
        value: Schema::Str,
    };
    assert_eq!(
        Schema::keyed_map(Vec::new(), vec![str_to_int.clone(), int_to_str.clone()]),
        Schema::keyed_map(Vec::new(), vec![int_to_str, str_to_int]),
        "and two clause lists differing only in order"
    );

    // The domain is not. A key named with what the closed record already gives
    // every key it does not name is outside `dom`, and the two are two terms.
    let empty = Schema::record(Vec::new(), Openness::Closed);
    let redundant = Schema::record(vec![named("a", Schema::Nothing, false)], Openness::Closed);
    assert_ne!(
        empty, redundant,
        "deviation 3: the constructor reads the field list as written"
    );

    // And the operators read it, which is what makes them functions of the set
    // where `==` is not.
    assert_eq!(
        empty.with_records_open(Openness::Open),
        redundant.with_records_open(Openness::Open),
        "the domain is read before the rewrite"
    );
    assert_eq!(
        empty.with_records_open(Openness::Closed),
        redundant.with_records_open(Openness::Closed),
    );
}

// THEORY: open-and-close-are-term-rewrites
/// Opening a record that already claims a region leaves one clause, not two.
///
/// A `TypedDict` builds exactly this: named fields, and `str => anything` for
/// the keys it does not name. Freeing the key-types that clause leaves over
/// gives two clauses carrying one value between them, and two clauses with one
/// value are one clause over the union of their keys -- which is the whole key
/// space, so it is the catch-all a record opened has always had.
///
/// Spelling it as two is one set under two terms, and where the region claimed
/// holds a literal it costs the pair: the region freed is the literal's
/// complement, which the descriptor's map lowering declines, so the same set
/// written the long way is decided one way and not the other. The merge is
/// what keeps `open` inside the decided fragment there.
#[test]
fn opening_a_record_that_claims_a_region_leaves_one_clause() {
    let claimed = MapClause {
        key: Schema::Str,
        value: Schema::ANYTHING,
    };
    let typed_dict = Schema::KeyedMap {
        fields: Arc::from([Field {
            name: "a".into(),
            schema: Schema::Int,
            required: true,
        }]),
        defaults: vec![claimed].into(),
    };

    let Schema::KeyedMap { fields, defaults } = typed_dict.with_records_open(Openness::Open) else {
        panic!("a record opened into a non-map");
    };
    assert_eq!(fields.len(), 1, "the named field is untouched");
    assert_eq!(
        defaults.to_vec(),
        vec![MapClause::top()],
        "one value over every key is one clause"
    );
}

/// A transform leaves the tree in the shape the constructors guarantee.
///
/// Opening the records in `{a: int} | ~{a: int}` maps both sides to one
/// schema beside its own complement -- a shape `union` folds away, and one a
/// rule downstream is entitled never to meet. The descent refolds for that
/// reason; reindexing does not, because a relabeling that changed the shape
/// would not be one.
#[test]
fn with_records_open_refolds_a_pair_it_creates() {
    let closed = Schema::record(
        vec![Field {
            name: "a".into(),
            schema: Schema::Int,
            required: true,
        }],
        Openness::Closed,
    );
    let pair = Schema::Union(
        vec![
            closed.clone(),
            Schema::Complement(Arc::new(closed.with_records_open(Openness::Open))),
        ]
        .into(),
    );

    assert!(
        matches!(pair, Schema::Union(_)),
        "the two differ before the transform"
    );
    assert_eq!(
        pair.with_records_open(Openness::Open),
        Schema::ANYTHING,
        "and are one schema and its complement after it"
    );
}

/// An opened map carries its clauses in the constructor's order.
///
/// Opening folds the region no clause claims into the clause carrying the same
/// value, wherever that clause stood. Two orders of one clause list are one
/// schema, so the result must equal its own fields and clauses rebuilt by the
/// constructor -- which is also what makes it render as they do.
#[test]
fn an_opened_map_is_its_clauses_in_the_constructors_order() {
    let map = Schema::keyed_map(
        vec![],
        vec![
            MapClause {
                key: Schema::Int,
                value: Schema::ANYTHING,
            },
            MapClause {
                key: Schema::Str,
                value: Schema::Int,
            },
        ],
    );
    let opened = map.with_records_open(Openness::Open);
    let Schema::KeyedMap { fields, defaults } = &opened else {
        panic!("a map opened into a non-map");
    };
    assert_eq!(
        opened,
        Schema::keyed_map(fields.to_vec(), defaults.to_vec())
    );
}

// THEORY: open-and-close-are-term-rewrites
#[test]
fn with_records_open_keeps_the_region_a_mapping_claims() {
    // A clause's own region is not the operator's to touch: closing sends the
    // key-types *no* clause claims to bottom, and the paper's own example keeps
    // `String => Bool` through exactly that move. So a mapping closed is the
    // mapping, and a guard that skips it on `!fields.is_empty()` reads "has a
    // name" for "is a record".
    let mapping = Schema::KeyedMap {
        fields: Arc::from([]),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::Int,
        }]
        .into(),
    };
    let Schema::KeyedMap { fields, defaults } = mapping.with_records_open(Openness::Closed) else {
        panic!("a mapping closed into a non-map");
    };
    assert!(fields.is_empty());
    assert_eq!(
        defaults.to_vec(),
        vec![MapClause {
            key: Schema::Str,
            value: Schema::Int
        }]
    );
}

#[test]
fn fresh_self_token_is_unique_per_call() {
    // Nested `recursive` definitions must not resolve each other's
    // self-references, which holds only if successive tokens differ. A
    // constant token would collide, so assert two calls disagree.
    assert_ne!(fresh_self_token(), fresh_self_token());
}

/// The three algebraic constructors own the identity of their own arity. A
/// nullary union is the bottom and a nullary meet is the top, so no consumer
/// of a member list receives a node it has to special-case -- which is what
/// the render did not do.
#[test]
fn the_nullary_operations_are_their_identities() {
    assert_eq!(Schema::union([]), Schema::Nothing);
    assert_eq!(Schema::meet([]), Schema::ANYTHING);
    // A non-empty list arrives in the lattice normal form: idempotence and
    // the identities are settled where the schema is built, and one member
    // is returned unwrapped rather than as a join of one.
    assert_eq!(Schema::union([Schema::Int, Schema::Int]), Schema::Int);
    assert_eq!(Schema::meet([Schema::Int]), Schema::Int);
    assert_eq!(Schema::union([Schema::Int, Schema::Nothing]), Schema::Int);
    assert_eq!(Schema::meet([Schema::Int, Schema::ANYTHING]), Schema::Int);
    // Commutativity: two spellings of one join are one schema.
    assert_eq!(
        Schema::union([Schema::Str, Schema::Int]),
        Schema::union([Schema::Int, Schema::Str])
    );
    // Associativity: a nested join is flattened into the one above it.
    assert_eq!(
        Schema::union([Schema::Int, Schema::union([Schema::Str, Schema::Bytes])]),
        Schema::union([Schema::Int, Schema::Str, Schema::Bytes])
    );
    assert_eq!(
        Schema::Int.complement(),
        Schema::Complement(Arc::new(Schema::Int))
    );
}

/// The rebuilding walk and the reading traversal describe the same child set.
/// `map_children` reconstructs a node and `children` reads it, so nothing but
/// this holds one to the other when a variant gains a child schema -- and a
/// measure that reads a different child set than the map writes makes two size
/// measures disagree.
#[test]
fn the_functor_and_the_traversal_describe_the_same_children() {
    for schema in every_variant() {
        let mapped = Cell::new(0usize);
        schema.map_children(&|child| {
            mapped.set(mapped.get() + 1);
            child.clone()
        });
        assert_eq!(
            mapped.get(),
            schema.children().count(),
            "map_children and children disagree on {schema:?}"
        );
    }
}

/// A node rebuilt with its own children is the node, and rebuilt by two steps in
/// turn is rebuilt by the two composed: so a rewrite split into passes over one
/// level reads as the one pass it is, and the rebuild adds nothing of its own.
#[test]
fn the_functor_keeps_the_identity_and_composition() {
    let listed = |s: &Schema| Schema::list(SeqShape::homogeneous(s.clone()));
    let set = |s: &Schema| Schema::set(s.clone());
    let named = |_: &Schema| Schema::Str;
    let steps: [&dyn Fn(&Schema) -> Schema; 4] = [&listed, &set, &named, &Schema::clone];
    for schema in every_variant() {
        assert_eq!(schema.map_children(&Schema::clone), schema);
        for first in steps {
            for then in steps {
                assert_eq!(
                    schema.map_children(&first).map_children(&then),
                    schema.map_children(&|child| then(&first(child))),
                    "{schema:?}"
                );
            }
        }
    }
}

/// A rewrite that moves one child of a node leaves the others and the payloads where
/// they stand: the node it gives is the node built with that child moved. A record's
/// clauses are kept where only a field moves, and its fields where only a clause does.
#[test]
fn a_rewrite_of_one_child_keeps_the_rest_of_its_node() {
    let class = |index| Schema::Instance(ClassIx::new(index));
    for schema in every_variant() {
        for moved in 0..schema.children().count() {
            let holding = |index| {
                let at = Cell::new(0);
                schema.map_children(&|child| {
                    if at.replace(at.get() + 1) == moved {
                        class(index)
                    } else {
                        child.clone()
                    }
                })
            };
            assert_eq!(
                holding(0).reindexed(&[1], DefShift::new(0)),
                holding(1),
                "{schema:?}"
            );
        }
    }
}

/// Both size measures read the same child set and differ only in what each
/// node contributes on its own: a node is always one level, and always one
/// node plus the constraints a refinement carries, which are payloads rather
/// than child schemas. Neither measure can read a child the other misses.
#[test]
fn both_size_measures_read_the_shared_traversal() {
    let depth = |schema: &Schema| schema.measure(&|_| true, &mut Vec::new()).depth;
    for schema in every_variant() {
        let children: Vec<&Schema> = schema.children().collect();
        let deepest = children.iter().map(|c| depth(c)).max().unwrap_or(0);
        let total: usize = children.iter().map(|c| c.node_count()).sum();
        assert_eq!(depth(&schema), 1 + deepest);
        assert_eq!(schema.node_count(), schema.own_nodes() + total);
    }
}

/// The guard is a two-element lattice in which crossing a structural
/// constructor absorbs: nothing below one is unguarded, however deeply it
/// nests. The absorbing element is `join`'s, so no structural arm states it by
/// hand.
#[test]
fn the_guard_join_absorbs_at_yes() {
    assert_eq!(Guarded::No.join(Guarded::No), Guarded::No);
    for other in [Guarded::No, Guarded::Yes] {
        assert_eq!(Guarded::Yes.join(other), Guarded::Yes);
        assert_eq!(other.join(Guarded::Yes), Guarded::Yes);
    }
}

/// Which constructors guard is a property of the node, stated once. A
/// reference below a structural constructor is productive; below an algebraic
/// one it is not, because the combinator does not consume an unfolding step.
#[test]
fn only_the_structural_constructors_guard_their_children() {
    for schema in every_variant() {
        let guards = matches!(
            schema,
            Schema::Seq { .. }
                | Schema::Coll { .. }
                | Schema::KeyedMap { .. }
                | Schema::AttrRecord { .. }
        );
        assert_eq!(
            schema.guards_children(),
            if guards { Guarded::Yes } else { Guarded::No },
            "{schema:?}"
        );
    }
}

#[test]
fn schema_equality_is_structural() {
    assert_eq!(
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        Schema::list(SeqShape::homogeneous(Schema::Int))
    );
    assert_ne!(
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        Schema::list(SeqShape::homogeneous(Schema::Str))
    );
    assert_ne!(
        Schema::Literal(ConstIx::new(0)),
        Schema::Literal(ConstIx::new(1))
    );
}

#[test]
fn resolve_self_replaces_only_the_matching_token() {
    let body = Schema::list(SeqShape::homogeneous(Schema::SelfRef(1)));
    let resolved = body.resolve_self(1, DefIx::new(3));
    assert_eq!(homogeneous_elem(&resolved), &Schema::Ref(DefIx::new(3)));
    assert!(matches!(
        Schema::SelfRef(2).resolve_self(1, DefIx::new(3)),
        Schema::SelfRef(2)
    ));
}

#[test]
fn a_self_reference_is_found_at_any_depth_and_a_finished_reference_is_not() {
    let marker = Schema::SelfRef(7);
    let nested = Schema::Complement(Arc::new(Schema::list(SeqShape::homogeneous(
        Schema::Union(vec![Schema::Int, marker.clone()].into()),
    ))));
    assert!(marker.holds_a_self_ref());
    assert!(nested.holds_a_self_ref());
    // A reference names a finished definition, which the caller's table holds
    // and the caller asks; the walk does not follow it.
    let finished = Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0))));
    assert!(!finished.holds_a_self_ref());
    assert!(!Schema::Int.holds_a_self_ref());
}

// THEORY: guarded-recursion
#[test]
fn contractivity_requires_a_structural_guard() {
    assert!(
        !Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0))))
            .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
    assert!(Schema::Ref(DefIx::new(0)).occurs_unguarded(DefIx::new(0), Guarded::No));
    assert!(
        Schema::Union(vec![Schema::Int, Schema::Ref(DefIx::new(0))].into())
            .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
    assert!(
        !Schema::list(SeqShape::homogeneous(Schema::Union(
            vec![Schema::Int, Schema::Ref(DefIx::new(0))].into()
        )))
        .occurs_unguarded(DefIx::new(0), Guarded::No)
    );
}

#[test]
fn reindexed_moves_a_ref_by_the_definition_offset() {
    let moved = Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0))))
        .reindexed(&moved_by(7), DefShift::new(4));
    assert_eq!(homogeneous_elem(&moved), &Schema::Ref(DefIx::new(4)));
    assert!(matches!(
        Schema::SelfRef(9).reindexed(&moved_by(1), DefShift::new(1)),
        Schema::SelfRef(9)
    ));
}

#[test]
fn reindexed_maps_pool_indices_through_the_table() {
    let schema = Schema::Union(
        vec![
            Schema::Literal(ConstIx::new(0)),
            Schema::Instance(ClassIx::new(1)),
            Schema::Refine {
                base: Arc::new(Schema::Int),
                constraints: vec![Constraint::Ge(OperandIx::new(0)), Constraint::MinLen(2)].into(),
            },
            Schema::Ref(DefIx::new(0)),
        ]
        .into(),
    );
    let reindexed = schema.reindexed(&[10, 11], DefShift::new(5));
    assert_eq!(
        reindexed,
        Schema::Union(
            vec![
                Schema::Literal(ConstIx::new(10)),  // 0 -> table[0] = 10
                Schema::Instance(ClassIx::new(11)), // 1 -> table[1] = 11
                Schema::Refine {
                    base: Arc::new(Schema::Int),
                    // Ge index remaps through the table; MinLen is a length, untouched.
                    constraints: vec![Constraint::Ge(OperandIx::new(10)), Constraint::MinLen(2)]
                        .into(),
                },
                Schema::Ref(DefIx::new(5)), // ref offset by def_offset = 5
            ]
            .into()
        )
    );
}

/// A table that sends two slots past each other leaves a refinement's
/// constraints and a map's clauses in the order construction gives them.
///
/// `Ge(3), Ge(5)` built in its own pool is `Ge(0), Ge(1)`, and `Ge(5), Ge(3)`
/// built in another is the same list over the other order of the two values.
/// Interning the second beside the first swaps its slots, and the list it held
/// is then the first one backwards: one refinement to `==`, which reads through
/// the slots, and two to a union, which compares terms and keeps both.
#[test]
fn a_remap_that_swaps_two_slots_leaves_each_set_in_order() {
    let swap = [1, 0];
    let bounds = Schema::refine(
        Schema::Int,
        vec![
            Constraint::Ge(OperandIx::new(0)),
            Constraint::Ge(OperandIx::new(1)),
        ],
    );
    assert_eq!(bounds.reindexed(&swap, DefShift::new(0)), bounds);

    let keyed = |first: Schema, second: Schema| {
        Schema::keyed_map(
            Vec::new(),
            vec![
                MapClause::of(Schema::Literal(ConstIx::new(0)), first),
                MapClause::of(Schema::Literal(ConstIx::new(1)), second),
            ],
        )
    };
    assert_eq!(
        keyed(Schema::Int, Schema::Str).reindexed(&swap, DefShift::new(0)),
        keyed(Schema::Str, Schema::Int)
    );
}

#[test]
fn refine_delegates_label_and_code_to_its_base() {
    let refined = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::MinLen(1)].into(),
    };
    assert_eq!(refined.expected(), "str");
    assert_eq!(refined.error_code(), "string_type");
}

/// The escaped-marker walk: which token is open is the caller's fact, and
/// this brings the traversal that finds every marker to ask about.
///
/// The binding refuses a validator carrying a marker no open definition
/// claims, and that refusal is the whole reason a placeholder kept past its
/// builder cannot build a schema whose back edge points at nothing. Tested
/// here against the walk, so a marker the traversal fails to reach is a
/// failure rather than a validator that silently admits no value.
#[test]
fn the_escaped_marker_walk_finds_a_marker_wherever_it_sits() {
    let open_none: &dyn Fn(u64) -> bool = &|_| false;
    let open_all: &dyn Fn(u64) -> bool = &|_| true;
    let open_seven: &dyn Fn(u64) -> bool = &|token| token == 7;
    let escapes = |schema: &Schema, is_open: &dyn Fn(u64) -> bool| {
        schema.measure(is_open, &mut Vec::new()).escaped_self_ref
    };

    // A bare marker is the shortest case, and the one an arm that only
    // recursed into children would miss: a marker has no children.
    assert!(escapes(&Schema::SelfRef(7), open_none));
    // Open is the other answer, and it is the common one: inside the builder
    // of the definition the marker stands for, every schema carries it.
    assert!(!escapes(&Schema::SelfRef(7), open_all));
    // Which token is which is the caller's fact, so two markers under one
    // predicate answer differently.
    assert!(!escapes(&Schema::SelfRef(7), open_seven));
    assert!(escapes(&Schema::SelfRef(9), open_seven));

    // A schema with no marker at all is the finished shape, and `recursive`
    // returns one: the marker it minted is a back edge by then.
    assert!(!escapes(&Schema::Ref(DefIx::new(0)), open_none));
    assert!(!escapes(&Schema::Int, open_none));

    // Buried, under each way a schema holds a child: an escaped marker
    // anywhere in the tree is one the validator must not carry.
    let buried = Schema::union([
        Schema::Int,
        Schema::list(SeqShape::prefix_tail(
            [Schema::Str],
            Schema::set(Schema::SelfRef(9)),
        )),
    ]);
    assert!(escapes(&buried, open_none));
    assert!(!escapes(&buried, open_all));
}

#[test]
fn field_is_cloneable_and_carries_its_flag() {
    let field = Field {
        name: "n".into(),
        schema: Schema::Int,
        required: false,
    };
    let copy = field.clone();
    assert_eq!(&*copy.name, "n");
    assert!(!copy.required);
    assert_eq!(copy.schema, Schema::Int);
}

#[test]
fn a_shape_is_the_three_spellings_and_nothing_else() {
    // The three forms a caller can write, and what each one is. There is no
    // fourth: a shape is a prefix and an optional tail, so the question the
    // old `linear` answered -- is this regex one of the shapes the frontend
    // builds? -- has no way left to answer no.
    let homogeneous = SeqShape::homogeneous(Schema::Int);
    assert!(homogeneous.prefix.is_empty());
    assert_eq!(homogeneous.tail.as_deref(), Some(&Schema::Int));

    let fixed = SeqShape::fixed([Schema::Int, Schema::Str]);
    assert_eq!(fixed.prefix.to_vec(), vec![Schema::Int, Schema::Str]);
    assert!(fixed.tail.is_none());

    let prefixed = SeqShape::prefix_tail([Schema::Str], Schema::Int);
    assert_eq!(prefixed.prefix.to_vec(), vec![Schema::Str]);
    assert_eq!(prefixed.tail.as_deref(), Some(&Schema::Int));

    // The empty sequence, which `fixed` of nothing is and `Default` gives.
    assert_eq!(SeqShape::fixed([]), SeqShape::default());
    assert!(SeqShape::default().prefix.is_empty() && SeqShape::default().tail.is_none());
}

#[test]
fn sequence_transforms_reach_the_prefix_and_the_tail() {
    // A shape with a Ref in its prefix and a SelfRef in its tail, so every
    // element a transform must reach is one it would miss by handling only
    // the other.
    let seq = Schema::list(SeqShape::prefix_tail(
        [Schema::Ref(DefIx::new(0))],
        Schema::SelfRef(7),
    ));

    // The Ref sits under the sequence guard, so it is not unguarded.
    assert!(!seq.occurs_unguarded(DefIx::new(0), Guarded::No));
    // with_records_open preserves the sequence shape.
    assert!(matches!(
        seq.with_records_open(Openness::Open),
        Schema::Seq { .. }
    ));

    // reindexed moves the prefix's Ref by the definitions offset.
    let Schema::Seq { shape, .. } = seq.reindexed(&moved_by(0), DefShift::new(5)) else {
        panic!("shape preserved")
    };
    assert_eq!(shape.prefix.to_vec(), vec![Schema::Ref(DefIx::new(5))]);

    // resolve_self rewrites the tail's SelfRef into a Ref.
    let Schema::Seq { shape, .. } = seq.resolve_self(7, DefIx::new(3)) else {
        panic!("shape preserved")
    };
    assert_eq!(shape.tail.as_deref(), Some(&Schema::Ref(DefIx::new(3))));
}

#[test]
fn keyed_map_transforms_recurse_through_fields_and_defaults() {
    let schema = Schema::KeyedMap {
        fields: vec![Field {
            name: "f".into(),
            schema: Schema::Ref(DefIx::new(0)),
            required: true,
        }]
        .into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: Schema::SelfRef(7),
        }]
        .into(),
    };
    // Both the field's Ref and the default's SelfRef sit under the map guard.
    assert!(!schema.occurs_unguarded(DefIx::new(0), Guarded::No));
    // reindexed moves the field's Ref by the definitions offset.
    let Schema::KeyedMap { fields, .. } = schema.reindexed(&moved_by(0), DefShift::new(5)) else {
        panic!("shape preserved")
    };
    assert_eq!(fields[0].schema, Schema::Ref(DefIx::new(5)));
    // resolve_self rewrites the default clause's SelfRef into a Ref.
    let Schema::KeyedMap { defaults, .. } = schema.resolve_self(7, DefIx::new(3)) else {
        panic!("shape preserved")
    };
    assert_eq!(defaults[0].value, Schema::Ref(DefIx::new(3)));
}

fn not(s: Schema) -> Schema {
    Schema::Complement(Arc::new(s))
}

#[test]
fn construction_folds_the_complement_laws_and_the_relations_decide_the_kinds() {
    // X ∩ ¬X = ⊥ and X ∪ ¬X = ⊤, folded where the schema is built.
    assert_eq!(
        Schema::meet([Schema::Int, Schema::Int.complement()]),
        Schema::Nothing
    );
    assert_eq!(
        Schema::union([Schema::Int, Schema::Int.complement()]),
        Schema::ANYTHING
    );
    // The law is the complementary pair itself, not scalar-region coverage: an
    // opaque member has no region, so `X ∪ ¬X` here is decided only by finding
    // the pair, with the whole universe left unaccounted for by the bitset.
    let opaque = Schema::list(SeqShape::homogeneous(Schema::Int));
    assert_eq!(
        Schema::union([opaque.clone(), opaque.complement()]),
        Schema::ANYTHING
    );
    // Disjoint basics and disjoint container kinds give an empty intersection,
    // which needs a decision rather than a law: the meet is built as written
    // and the relation proves it empty.
    let kinds = Schema::meet([Schema::Int, Schema::Str]);
    assert!(matches!(kinds, Schema::Intersection(_)));
    assert!(kinds.is_empty());
    assert!(
        Schema::meet([
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            Schema::set(Schema::Int),
        ])
        .is_empty()
    );
    // bool ⊆ int, so their intersection is not empty.
    assert!(!Schema::meet([Schema::Bool, Schema::Int]).is_empty());
}

// THEORY: any-is-the-top-spelled
/// Every relation answers the same for both spellings of the top, wherever
/// the top sits in a schema.
///
/// The equality, ordering and hash impls make this hold of any rule keyed on
/// them, which is every rule here; what they cannot stop is a rule that
/// matches the payload directly, and this is what would catch one.
#[test]
fn no_relation_can_tell_the_two_spellings_apart() {
    let around = |top: Schema| {
        [
            top.clone(),
            Schema::Union(vec![top.clone(), Schema::Int].into()),
            Schema::Intersection(vec![top.clone(), Schema::Str].into()),
            Schema::Complement(Arc::new(top.clone())),
            Schema::list(SeqShape::homogeneous(top.clone())),
            Schema::set(top),
        ]
    };
    let others = [
        Schema::ANYTHING,
        Schema::Nothing,
        Schema::Int,
        Schema::Str,
        Schema::list(SeqShape::homogeneous(Schema::Int)),
    ];
    // Equality, ordering and hashing agree, which is what every rule that
    // keys on one of them relies on.
    let hash_of = |schema: &Schema| {
        use core::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        schema.hash(&mut hasher);
        hasher.finish()
    };
    assert_eq!(Spelling::Any, Spelling::Top);
    assert_eq!(
        Spelling::Any.cmp(&Spelling::Top),
        core::cmp::Ordering::Equal
    );
    assert_eq!(
        Spelling::Any.partial_cmp(&Spelling::Top),
        Some(core::cmp::Ordering::Equal)
    );
    assert_eq!(
        Schema::ANY.cmp(&Schema::ANYTHING),
        core::cmp::Ordering::Equal
    );
    assert_eq!(hash_of(&Schema::ANY), hash_of(&Schema::ANYTHING));

    for (any, top) in around(Schema::ANY)
        .into_iter()
        .zip(around(Schema::ANYTHING))
    {
        assert_eq!(any, top, "the spellings are one schema");
        assert_eq!(any.is_empty(), top.is_empty(), "{any:?}");
        for other in &others {
            assert_eq!(
                any.is_subtype_of(other),
                top.is_subtype_of(other),
                "{any:?}"
            );
            assert_eq!(
                other.is_subtype_of(&any),
                other.is_subtype_of(&top),
                "{any:?}"
            );
            assert_eq!(any.disjoint(other), top.disjoint(other), "{any:?}");
        }
    }
}

// THEORY: any-is-the-top-spelled
/// `Any` is the top, spelled, so the complement laws hold of it: it is the
/// same node as `anything`, and a rule cannot tell the two apart because the
/// spelling compares equal. What survives is the spelling itself, which
/// construction carries through an identity so `repr` still gives back what
/// the user wrote.
#[test]
fn the_complement_laws_hold_of_the_top_however_it_is_spelled() {
    assert_eq!(Schema::ANY, Schema::ANYTHING);
    for top in [Schema::ANY, Schema::ANYTHING] {
        assert_eq!(
            Schema::meet([top.clone(), top.clone().complement()]),
            Schema::Nothing
        );
        assert_eq!(
            Schema::union([top.clone(), top.clone().complement()]),
            Schema::ANYTHING
        );
        assert_eq!(top.clone().complement(), Schema::Nothing);
    }
    // Mixed spellings are one set, so the law fires across them too.
    assert_eq!(
        Schema::meet([Schema::ANY, Schema::ANYTHING.complement()]),
        Schema::Nothing
    );
    // And the spelling survives an identity, which is what `repr` reads.
    assert!(matches!(
        Schema::union([Schema::ANY, Schema::Int]),
        Schema::Anything(Spelling::Any)
    ));

    // The laws are about the *set*, and the fold above is one way to reach
    // them: construction builds the term folded. The decision is the other, and it reads a
    // term the fold never touched, so the two together say the spelling is
    // invisible to both halves of the tree rather than folded away before
    // either looks. Built through the enum rather than through `meet`/`join`,
    // which would fold on the way in and leave nothing to decide.
    for top in [Schema::ANY, Schema::ANYTHING] {
        assert!(Schema::Intersection(vec![top.clone(), not(top.clone())].into()).is_empty());
        assert!(not(top.clone()).is_empty());
        assert!(Schema::Int.is_subtype_of(&top));
        assert!(top.is_subtype_of(&Schema::ANYTHING));
        assert!(Schema::ANYTHING.is_subtype_of(&top));
    }
    // Across the two spellings, which is the pair a rule could tell apart.
    assert!(Schema::Intersection(vec![Schema::ANY, not(Schema::ANYTHING)].into()).is_empty());
    assert!(Schema::Intersection(vec![Schema::ANYTHING, not(Schema::ANY)].into()).is_empty());
}

#[test]
fn disjoint_is_sound_for_the_decidable_fragment() {
    assert!(Schema::Int.disjoint(&Schema::Str));
    assert!(Schema::Int.disjoint(&Schema::Float));
    // Every concrete tag is disjoint from a distinct one.
    assert!(Schema::NoneType.disjoint(&Schema::Int));
    assert!(Schema::Bytes.disjoint(&Schema::Str));
    let list_int = Schema::list(SeqShape::homogeneous(Schema::Int));
    let tuple_empty = Schema::tuple(SeqShape::fixed([]));
    assert!(tuple_empty.disjoint(&list_int)); // tuple vs list
    assert!(Schema::frozen_set(Schema::Int).disjoint(&Schema::set(Schema::Int)));
    assert!(
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        })
        .disjoint(&Schema::Int)
    ); // dict vs int
    // Nothing is disjoint from everything.
    assert!(Schema::Nothing.disjoint(&Schema::Int));
    assert!(Schema::Int.disjoint(&Schema::Nothing));
    // Same tag is not disjoint: two list types share the empty list.
    assert!(!list_int.disjoint(&Schema::list(SeqShape::homogeneous(Schema::Str))));
    assert!(!Schema::Bool.disjoint(&Schema::Int)); // bool is a subtype of int
    assert!(!Schema::Int.disjoint(&Schema::Int));
    // Conservative where the core cannot decide soundly.
    assert!(!Schema::Literal(ConstIx::new(0)).disjoint(&Schema::Int));
    assert!(!Schema::Instance(ClassIx::new(0)).disjoint(&Schema::Int));
    // A refinement is disjoint exactly when its base is.
    let refined = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
    };
    assert!(refined.disjoint(&Schema::Str));
    assert!(!refined.disjoint(&Schema::Int));
}

/// Unfolding reads the body while it has unfoldings and puts the bound where
/// the reference stood once it has none -- the top in a positive position, the
/// bottom in a negative one, and a complement is what flips between them.
#[test]
fn unfolding_reads_the_body_then_stands_in_the_bound_the_position_makes_sound() {
    let defs = vec![Schema::Int];
    let reference = Schema::Ref(DefIx::new(0));

    assert_eq!(reference.unfolded(&defs, 1, Polarity::Widen), Schema::Int);
    assert_eq!(reference.unfolded(&defs, 1, Polarity::Narrow), Schema::Int);
    assert_eq!(
        reference.unfolded(&defs, 0, Polarity::Widen),
        Schema::ANYTHING
    );
    assert_eq!(
        reference.unfolded(&defs, 0, Polarity::Narrow),
        Schema::Nothing
    );

    // Under a complement the polarity flips, so the cut inside is the other
    // bound: `~Ref` in a positive position over-approximates as `~nothing`.
    let negated = Schema::Complement(Arc::new(reference.clone()));
    assert_eq!(
        negated.unfolded(&defs, 0, Polarity::Widen),
        Schema::Complement(Arc::new(Schema::Nothing))
    );
    assert_eq!(
        negated.unfolded(&defs, 0, Polarity::Narrow),
        Schema::Complement(Arc::new(Schema::ANYTHING))
    );

    // A schema with no reference comes back as it stands.
    assert_eq!(Schema::Int.unfolded(&defs, 1, Polarity::Widen), Schema::Int);
}

// THEORY: an-opaque-part-has-two-bounds
/// A schema is cut to a bound at each atom nothing is known of, the top where it is widened
/// and the bottom where it is narrowed, turned over by a complement and read through every
/// container, and is its own bound where every atom is known.
#[test]
fn an_unknown_atom_is_cut_to_the_bound_its_place_asks() {
    let known = |atom: Atom<'_>| match atom {
        Atom::Node(node) => matches!(node, Schema::Literal(_)),
        Atom::Constraint(constraint) => !matches!(constraint, Constraint::Predicate(_)),
    };
    let widened = |schema: &Schema| schema.materialized(Polarity::Widen, &known);
    let narrowed = |schema: &Schema| schema.materialized(Polarity::Narrow, &known);
    let class = Schema::Instance(ClassIx::new(0));
    let rule = Constraint::Predicate(PredIx::new(0));
    let ruled = Schema::refine(Schema::Str, vec![Constraint::MinLen(1), rule.clone()]);
    let long = Schema::refine(Schema::Str, vec![Constraint::MinLen(1)]);
    for unknown in [
        class.clone(),
        Schema::attr_record(vec![Attribute {
            name: "a".into(),
            schema: Schema::Int,
        }]),
        Schema::Ref(DefIx::new(0)),
        Schema::SelfRef(0),
    ] {
        assert_eq!(widened(&unknown), Some(Schema::ANYTHING), "{unknown:?}");
        assert_eq!(narrowed(&unknown), Some(Schema::Nothing), "{unknown:?}");
    }
    assert_eq!(widened(&ruled), Some(long.clone()));
    assert_eq!(narrowed(&ruled), Some(Schema::Nothing));
    let outside = ruled.clone().complement();
    assert_eq!(widened(&outside), Some(Schema::Nothing.complement()));
    assert_eq!(narrowed(&outside), Some(long.clone().complement()));

    let list_of = |item: Schema| Schema::list(SeqShape::homogeneous(item));
    assert_eq!(
        widened(&list_of(ruled.clone())),
        Some(list_of(long.clone()))
    );
    let record_of = |value: Schema, key: Schema| {
        let field = Field {
            name: "a".into(),
            schema: value,
            required: true,
        };
        let clause = MapClause {
            key,
            value: Schema::Int,
        };
        Schema::keyed_map(vec![field], vec![clause])
    };
    assert_eq!(
        widened(&record_of(class, ruled.clone())),
        Some(record_of(Schema::ANYTHING, long.clone()))
    );
    // What every value of a container holds empties it where nothing is left to hold: a
    // position, and the value under a required key, and neither an item of a list, which
    // the empty list goes without, nor an optional key's value.
    let pair = |item: Schema| Schema::tuple(SeqShape::fixed(vec![Schema::Int, item]));
    assert_eq!(narrowed(&pair(ruled.clone())), Some(Schema::Nothing));
    assert_eq!(widened(&pair(ruled.clone())), Some(pair(long.clone())));
    assert_eq!(
        narrowed(&record_of(ruled.clone(), Schema::Str)),
        Some(Schema::Nothing)
    );
    assert_eq!(
        narrowed(&list_of(ruled.clone())),
        Some(list_of(Schema::Nothing))
    );
    let optional = |value: Schema| {
        let field = Field {
            name: "a".into(),
            schema: value,
            required: false,
        };
        Schema::keyed_map(vec![field], vec![])
    };
    assert_eq!(
        narrowed(&optional(ruled.clone())),
        Some(optional(Schema::Nothing))
    );
    let bounded = |item: Schema| Schema::refine(list_of(item), vec![Constraint::MaxLen(2)]);
    assert_eq!(
        widened(&bounded(ruled.clone())),
        Some(bounded(long.clone()))
    );
    let of_rules = Schema::refine(list_of(ruled.clone()), vec![rule]);
    assert_eq!(widened(&of_rules), Some(list_of(long.clone())));

    // A union and a meet are built again by their constructors, which fold a bound away.
    let constant = Schema::Literal(ConstIx::new(0));
    assert_eq!(
        widened(&Schema::union([constant.clone(), ruled.clone()])),
        Some(Schema::union([constant.clone(), long.clone()]))
    );
    assert_eq!(
        narrowed(&Schema::union([constant.clone(), ruled.clone()])),
        Some(constant.clone())
    );
    assert_eq!(
        narrowed(&Schema::meet([list_of(Schema::Int), ruled])),
        Some(Schema::Nothing)
    );
    for every_atom_known in [constant, long.clone(), list_of(long)] {
        assert_eq!(widened(&every_atom_known), None);
        assert_eq!(narrowed(&every_atom_known), None);
    }
}

/// An unfolding builds one body for each definition, unfoldings left and
/// polarity, however many references name it: forty references to one
/// definition, unfolded twice, build the body once at each of the two depths
/// and once more under the complement, where the polarity flips. A copy per
/// reference builds forty-two. The tree is the same either way, since the
/// interner hands equal constructions one handle, so the count is what tells
/// the two apart.
#[test]
fn an_unfolding_builds_one_body_a_definition_depth_and_polarity() {
    let reference = || Schema::Ref(DefIx::new(0));
    let mut elements: Vec<Schema> = (0..40).map(|_| reference()).collect();
    elements.push(Schema::Complement(Arc::new(reference())));
    let defs = vec![Schema::Union(
        vec![Schema::Int, Schema::tuple(SeqShape::fixed(elements))].into(),
    )];
    crate::ir::BODIES_UNFOLDED.with(|built| built.set(0));
    let unfolded = reference().unfolded(&defs, 2, Polarity::Widen);
    let built = crate::ir::BODIES_UNFOLDED.with(std::cell::Cell::get);
    assert_eq!(built, 3, "{built} bodies built for {unfolded:?}");
}

/// The bodies unfolded of one table of definitions stand while it is the one asked under,
/// equal tables being one wherever they are held, and another's are its own.
#[test]
fn an_unfolded_body_is_read_back_under_its_own_definitions() {
    let reference = Schema::Ref(DefIx::new(0));
    let defs = |of: Schema| {
        vec![Schema::Union(
            vec![of, Schema::list(SeqShape::homogeneous(reference.clone()))].into(),
        )]
    };
    let built = |defs: &[Schema], unfolds| {
        crate::ir::BODIES_UNFOLDED.with(|built| built.set(0));
        let unfolded = reference.unfolded(defs, unfolds, Polarity::Widen);
        let count = crate::ir::BODIES_UNFOLDED.with(std::cell::Cell::get);
        (unfolded, count)
    };
    let once = |of: &Schema| {
        Schema::Union(
            vec![
                of.clone(),
                Schema::list(SeqShape::homogeneous(Schema::ANYTHING)),
            ]
            .into(),
        )
    };
    let (int, text) = (defs(Schema::Int), defs(Schema::Str));
    assert_eq!(built(&int, 1), (once(&Schema::Int), 1));
    assert_eq!(built(&int, 1), (once(&Schema::Int), 0));
    assert_eq!(
        built(&defs(Schema::Int), 1).1,
        0,
        "an equal table's are the same"
    );
    assert_eq!(built(&int, 2).1, 1, "one level more is one body more");
    assert_eq!(
        built(&text, 1),
        (once(&Schema::Str), 1),
        "another's are not"
    );
    assert_eq!(built(&int, 1), (once(&Schema::Int), 1));
    assert_eq!(
        reference.unfolded(&int, 1, Polarity::Narrow),
        Schema::Union(
            vec![
                Schema::Int,
                Schema::list(SeqShape::homogeneous(Schema::Nothing))
            ]
            .into()
        ),
        "nor is the other polarity's"
    );
}

/// A reference is found under every variant that holds a child, so the caller
/// that skips the rebuild for reference-free schemas skips none that need it.
#[test]
fn a_reference_is_found_under_every_child_holding_variant() {
    let reference = Schema::Ref(DefIx::new(0));
    let field = |schema: Schema| Field {
        name: "a".into(),
        schema,
        required: true,
    };
    let attribute = |schema: Schema| Attribute {
        name: "a".into(),
        schema,
    };
    let holders = [
        Schema::Union(vec![Schema::Int, reference.clone()].into()),
        Schema::Intersection(vec![Schema::Int, reference.clone()].into()),
        Schema::Complement(Arc::new(reference.clone())),
        Schema::set(reference.clone()),
        Schema::list(SeqShape::fixed([Schema::Int, reference.clone()])),
        Schema::list(SeqShape::prefix_tail([Schema::Int], reference.clone())),
        Schema::record(vec![field(reference.clone())], Openness::Closed),
        Schema::mapping(MapClause {
            key: reference.clone(),
            value: Schema::Int,
        }),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: reference.clone(),
        }),
        Schema::AttrRecord {
            fields: vec![attribute(reference.clone())].into(),
        },
        Schema::Refine {
            base: Arc::new(reference.clone()),
            constraints: vec![Constraint::MinLen(1)].into(),
        },
    ];
    for holder in &holders {
        assert!(holder.has_reference(), "{holder:?} holds a reference");
    }
    assert!(Schema::SelfRef(0).has_reference());
    assert!(!Schema::Int.has_reference());
    assert!(!Schema::list(SeqShape::homogeneous(Schema::Int)).has_reference());
}

/// Pruning keeps every definition the schema reaches -- through other
/// definitions included -- and renumbers the survivors in their old order.
#[test]
fn pruning_keeps_what_is_reached_and_renumbers_the_rest_in_order() {
    let reference = |index: usize| Schema::Ref(DefIx::new(index));

    // Everything reached: untouched.
    let (schema, defs) = pruned(reference(0), vec![Schema::Int]);
    assert_eq!(schema, reference(0));
    assert_eq!(defs, vec![Schema::Int]);

    // The middle definition is unreachable; the last one moves up by one and
    // the references to it move with it.
    let (schema, defs) = pruned(
        Schema::Union(vec![reference(0), reference(2)].into()),
        vec![Schema::Int, Schema::Str, Schema::Bytes],
    );
    assert_eq!(
        schema,
        Schema::Union(vec![reference(0), reference(1)].into())
    );
    assert_eq!(defs, vec![Schema::Int, Schema::Bytes]);

    // Reached through a definition's body rather than the schema itself.
    let (schema, defs) = pruned(
        reference(1),
        vec![
            Schema::Str,
            Schema::Complement(Arc::new(reference(2))),
            Schema::Int,
        ],
    );
    assert_eq!(schema, reference(0));
    assert_eq!(
        defs,
        vec![Schema::Complement(Arc::new(reference(1))), Schema::Int]
    );
}

/// Pruning stops at the last definition it reaches: a meet whose reference
/// the walk takes first, beside a tuple of two copies of the level below
/// sixty-four levels deep -- a tree of `2^64` nodes held in sixty-four -- is
/// answered without the tuple, and with every definition kept. A walk of the
/// tree would not end, so the pruning runs on a thread of its own under a
/// deadline, and the answer is compared rather than printed: equality reads
/// the shared children by pointer, a printout would walk them.
#[test]
fn pruning_stops_once_every_definition_is_reached() {
    let mut tree = Schema::Int;
    for _ in 0..64 {
        tree = Schema::tuple(SeqShape::fixed([tree.clone(), tree.clone()]));
    }
    // Raw, so no constructor reorders the members: the walk's stack takes the
    // last member first.
    let schema = Schema::Intersection(vec![tree, Schema::Ref(DefIx::new(0))].into());
    let (sent, received) = std::sync::mpsc::channel();
    let asked = schema.clone();
    std::thread::spawn(move || {
        let _ = sent.send(pruned(asked, vec![Schema::Int]));
    });
    let answer = received.recv_timeout(std::time::Duration::from_secs(10));
    assert!(
        answer.is_ok_and(|(kept, definitions)| kept == schema && definitions == [Schema::Int]),
        "pruning walked past the last definition it reached"
    );
}

/// Two spellings of one record, and of one map, are one term: fields are
/// ordered by name and clauses by their own order, with a repeat dropped.
#[test]
fn a_record_and_a_map_are_one_term_however_their_parts_are_written() {
    let field = |name: &str, schema: Schema| Field {
        name: name.into(),
        schema,
        required: true,
    };
    assert_eq!(
        Schema::record(
            vec![field("b", Schema::Str), field("a", Schema::Int)],
            Openness::Closed
        ),
        Schema::record(
            vec![field("a", Schema::Int), field("b", Schema::Str)],
            Openness::Closed
        )
    );
    let attribute = |name: &str, schema: Schema| Attribute {
        name: name.into(),
        schema,
    };
    assert_eq!(
        Schema::attr_record(vec![
            attribute("b", Schema::Str),
            attribute("a", Schema::Int)
        ]),
        Schema::attr_record(vec![
            attribute("a", Schema::Int),
            attribute("b", Schema::Str)
        ])
    );

    let clause = |key: Schema, value: Schema| MapClause { key, value };
    let one_way = Schema::keyed_map(
        vec![],
        vec![
            clause(Schema::Str, Schema::Int),
            clause(Schema::Int, Schema::Bool),
        ],
    );
    let other_way = Schema::keyed_map(
        vec![],
        vec![
            clause(Schema::Int, Schema::Bool),
            clause(Schema::Str, Schema::Int),
        ],
    );
    let repeated = Schema::keyed_map(
        vec![],
        vec![
            clause(Schema::Int, Schema::Bool),
            clause(Schema::Str, Schema::Int),
            clause(Schema::Int, Schema::Bool),
        ],
    );
    assert_eq!(one_way, other_way);
    assert_eq!(one_way, repeated);
    // And the order is a real one: the two clauses are still two.
    let Schema::KeyedMap { defaults, .. } = &one_way else {
        unreachable!()
    };
    assert_eq!(defaults.len(), 2);
}

/// A record that reopens drops a field its new catch-all already says, and
/// keeps the rest.
///
/// An optional field of the top under an open record is the catch-all written
/// twice: the clause admits the key with any value, and the field says the same
/// thing about that one key. The transform drops it -- and that is the one case
/// where it has to assemble the field list again rather than hand back the one
/// it mapped, which is why the two paths are asked here together.
#[test]
fn reopening_a_record_drops_the_field_its_catch_all_already_says() {
    let field = |name: &str, schema: Schema, required: bool| Field {
        name: name.into(),
        schema,
        required,
    };
    let open = Schema::record(
        vec![
            field("kept", Schema::Int, true),
            field("said", Schema::ANYTHING, false),
        ],
        Openness::Open,
    );
    let Schema::KeyedMap { fields, defaults } = open.with_records_open(Openness::Open) else {
        panic!("a record opens to a record")
    };
    assert_eq!(
        fields.iter().map(|f| &*f.name).collect::<Vec<_>>(),
        ["kept"],
        "the optional top field is what the catch-all says, so it is dropped"
    );
    assert_eq!(defaults.to_vec(), vec![MapClause::top()]);

    // And the field that says something the catch-all does not is kept, which
    // is the path that returns the mapped list rather than rebuilding it.
    let closed = Schema::record(vec![field("kept", Schema::Int, false)], Openness::Closed);
    let Schema::KeyedMap { fields, .. } = closed.with_records_open(Openness::Open) else {
        panic!("a record opens to a record")
    };
    assert_eq!(
        fields.iter().map(|f| &*f.name).collect::<Vec<_>>(),
        ["kept"]
    );
}

/// A mapping keeps the clause it was built with, and only the catch-all clause
/// is the shared one.
///
/// The empty clause list and the open record's `(anything, anything)` are the
/// same lists over and over, so both are allocated once and shared. A clause
/// that is neither is the map's own, and reading it as the catch-all would open
/// a mapping that names a narrower key or value.
#[test]
fn a_map_keeps_a_clause_that_is_not_the_catch_all() {
    let narrow = MapClause {
        key: Schema::Str,
        value: Schema::Int,
    };
    // Through the general constructor, which is where the two shared lists are
    // recognized: a clause that is neither empty nor the catch-all is the map's
    // own, and reading it as the catch-all would open a map that names a
    // narrower key or value.
    let Schema::KeyedMap { defaults, .. } = Schema::keyed_map(Vec::new(), vec![narrow.clone()])
    else {
        panic!("a keyed map is a keyed map")
    };
    assert_eq!(defaults.to_vec(), vec![narrow.clone()]);
    // The catch-all itself still reads as the catch-all, and the empty list as
    // the empty one.
    let Schema::KeyedMap { defaults, .. } = Schema::keyed_map(Vec::new(), vec![MapClause::top()])
    else {
        panic!("a keyed map is a keyed map")
    };
    assert_eq!(defaults.to_vec(), vec![MapClause::top()]);
    let Schema::KeyedMap { defaults, .. } = Schema::keyed_map(Vec::new(), Vec::new()) else {
        panic!("a keyed map is a keyed map")
    };
    assert!(defaults.is_empty());
    // The catch-all beside another clause stays a list of two: it is the *lone*
    // catch-all that is the shared list, not every list that begins with one. A
    // map that lost the second clause would print a set it does not denote,
    // since a clause list is what `repr` reads.
    let Schema::KeyedMap { defaults, .. } =
        Schema::keyed_map(Vec::new(), vec![MapClause::top(), narrow.clone()])
    else {
        panic!("a keyed map is a keyed map")
    };
    assert_eq!(defaults.len(), 2);
}

/// Every variant names itself, and names the code a report carries for it.
///
/// `expected` is the word a failure message puts after "expected", and
/// `error_code` is the string a caller branches on. Both are total over the
/// node set and both are read by the binding, so without this the core's own
/// suite would call neither for most variants -- the labels would be held by
/// the Python side alone, where a wrong one reads as a message somebody will
/// fix later.
///
/// Held here as a table over `every_variant`, which is the list the traversal
/// and the functor are already held to: a variant added to the enum arrives
/// with no label and no code, and this is where that shows.
///
/// The assertions are about *shape* rather than about the words, because the
/// words belong to the message and the snapshots pin those. A label that is
/// empty, or a code that is not the `snake_case` a caller matches on, is the
/// failure a table of literals cannot have.
#[test]
fn every_variant_names_itself_and_the_code_a_report_carries() {
    for schema in every_variant() {
        let expected = schema.expected();
        assert!(
            !expected.is_empty()
                && expected
                    .chars()
                    .all(|c| c.is_ascii_alphabetic() || c == ' '),
            "{schema:?} is expected as {expected:?}, which is not a word a message can use"
        );
        let code = schema.error_code();
        assert!(
            !code.is_empty()
                && code.chars().all(|c| c.is_ascii_lowercase() || c == '_')
                && !code.starts_with('_')
                && !code.ends_with('_'),
            "{schema:?} reports {code:?}, which is not a code a caller can match"
        );
    }

    // The two spellings of each container kind are two labels and two codes:
    // a list is never a tuple and a set is never a frozenset, so a caller
    // branching on either is told which it had.
    let list = Schema::list(SeqShape::homogeneous(Schema::Int));
    let tuple = Schema::tuple(SeqShape::homogeneous(Schema::Int));
    assert_ne!(list.expected(), tuple.expected());
    assert_ne!(list.error_code(), tuple.error_code());
    let set = Schema::set(Schema::Int);
    let frozen = Schema::frozen_set(Schema::Int);
    assert_ne!(set.expected(), frozen.expected());
    assert_ne!(set.error_code(), frozen.error_code());
}

/// Contractivity is a property of the whole definition table, not of one body.
///
/// A reference inside a *definition* the body names puts the occurrence behind
/// a `Ref`, which a walk over the body alone reads as a leaf. The guard follows
/// that edge, and the trail it keeps is what stops it following a cycle for
/// ever -- so a mutually recursive pair with no constructor between them is
/// unguarded, and the same pair with one is not.
///
/// The Python suite drives this through the frontend; the core's own suite did
/// not, which left the descent through a definition unreached by the sweep that
/// judges this crate.
#[test]
fn an_unguarded_occurrence_is_found_through_a_definition() {
    let first = DefIx::new(0);
    let second = DefIx::new(1);
    // Asked of the *body*, which is what the frontend asks it of: a bare
    // `Ref(target)` is the answer rather than the question, since a reference
    // that is the target reaches it in no steps at all.
    //
    // `X = Y`, `Y = X`: two references and no constructor between them, so the
    // occurrence of `X` reached from `X`'s body is unguarded.
    let bare = vec![Schema::Ref(second), Schema::Ref(first)];
    assert!(
        bare[0].occurs_unguarded_under(first, Guarded::No, &bare),
        "a cycle of references alone is not contractive"
    );

    // `X = [Y]`, `Y = X`: the constructor on the way round guards it.
    let guarded = vec![
        Schema::list(SeqShape::homogeneous(Schema::Ref(second))),
        Schema::Ref(first),
    ];
    assert!(
        !guarded[0].occurs_unguarded_under(first, Guarded::No, &guarded),
        "a constructor anywhere on the cycle makes it contractive"
    );

    // And the trail is what keeps the walk finite: `Y = Y` names itself, so the
    // descent meets a definition it is already inside and returns rather than
    // following the edge again.
    let selfish = vec![Schema::Ref(second), Schema::Ref(second)];
    assert!(!selfish[0].occurs_unguarded_under(first, Guarded::No, &selfish));

    // A reference naming no definition is a term the frontend never builds;
    // the guard reads it as reaching nothing rather than as a panic.
    assert!(!Schema::Ref(DefIx::new(9)).occurs_unguarded_under(first, Guarded::No, &bare));
}

/// A tree over every way a schema holds a child, with markers among its
/// leaves, for the measure property below.
fn measured_tree() -> impl proptest::strategy::Strategy<Value = Schema> {
    use proptest::prelude::*;
    let leaf = prop_oneof![
        Just(Schema::Int),
        Just(Schema::Str),
        Just(Schema::Ref(DefIx::new(0))),
        (0_u64..3).prop_map(Schema::SelfRef),
    ];
    leaf.prop_recursive(5, 48, 4, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 1..4).prop_map(|m| Schema::Union(m.into())),
            prop::collection::vec(inner.clone(), 1..4).prop_map(|m| Schema::Intersection(m.into())),
            inner.clone().prop_map(|s| Schema::Complement(Arc::new(s))),
            inner.clone().prop_map(Schema::set),
            (
                prop::collection::vec(inner.clone(), 0..3),
                prop::option::of(inner.clone())
            )
                .prop_map(|(prefix, tail)| Schema::list(match tail {
                    Some(tail) => SeqShape::prefix_tail(prefix, tail),
                    None => SeqShape::fixed(prefix),
                })),
            (inner.clone(), inner.clone(), inner.clone()).prop_map(|(field, key, value)| {
                Schema::keyed_map(
                    vec![Field {
                        name: "f".into(),
                        schema: field,
                        required: true,
                    }],
                    vec![MapClause { key, value }],
                )
            }),
            (inner, prop::sample::select(vec!["a", "b", "c"])).prop_map(|(s, text)| {
                Schema::Refine {
                    base: Arc::new(s),
                    constraints: vec![
                        Constraint::Regex(text.to_owned()),
                        Constraint::MinLen(1),
                        Constraint::Regex(format!("{text}{text}")),
                    ]
                    .into(),
                }
            }),
        ]
    })
}

proptest::proptest! {
    /// One walk reads what the four readings it stands for read: the depth as
    /// the recursion over every child defines it, the node count as
    /// `node_count`'s worklist counts it, an escaped marker as the recursion
    /// over every child finds one, and the patterns the recursion meets, the
    /// shallower first and of one depth in the order it meets them, appended
    /// to what the list held before.
    #[test]
    fn one_measure_is_the_depth_the_count_the_marker_test_and_the_patterns(
        tree in measured_tree(),
        open in 0_u64..4,
    ) {
        fn escapes(schema: &Schema, is_open: &dyn Fn(u64) -> bool) -> bool {
            match schema {
                Schema::SelfRef(token) => !is_open(*token),
                _ => schema.children().any(|child| escapes(child, is_open)),
            }
        }
        fn found<'a>(schema: &'a Schema, depth: usize, out: &mut Vec<(usize, &'a str)>) {
            if let Schema::Refine { constraints, .. } = schema {
                for constraint in constraints.iter() {
                    if let Constraint::Regex(text) = constraint {
                        out.push((depth, text));
                    }
                }
            }
            for child in schema.children() {
                found(child, depth + 1, out);
            }
        }
        let is_open: &dyn Fn(u64) -> bool = &|token| token < open;
        let mut patterns = vec!["held before"];
        let measure = tree.measure(is_open, &mut patterns);
        proptest::prop_assert_eq!(measure.depth, tree.depth());
        proptest::prop_assert_eq!(measure.nodes, tree.node_count());
        proptest::prop_assert_eq!(measure.escaped_self_ref, escapes(&tree, is_open));
        let mut met = Vec::new();
        found(&tree, 0, &mut met);
        met.sort_by_key(|(depth, _)| *depth);
        let mut expected = vec!["held before"];
        expected.extend(met.into_iter().map(|(_, text)| text));
        proptest::prop_assert_eq!(patterns, expected);
    }

    /// The resolution that keeps each subtree holding no marker is the rewrite
    /// of every node, and it answers `None` exactly where no marker of the
    /// token lies below: a marker of another token, or none, leaves the tree
    /// as it was. The two are held on trees whose member sets are sorted, as
    /// every constructor leaves them; the generator writes raw ones, which a
    /// rewrite of every node for a token it never draws sorts, where the
    /// resolution keeps a set it does not change as it was written.
    #[test]
    fn a_resolution_is_the_whole_rewrite_and_none_where_no_marker_lies(
        tree in measured_tree(),
        token in 0_u64..3,
    ) {
        fn rewritten(schema: &Schema, token: u64, ref_id: DefIx) -> Schema {
            match schema {
                Schema::SelfRef(t) if *t == token => Schema::Ref(ref_id),
                other => other.map_children(&|child| rewritten(child, token, ref_id)),
            }
        }
        fn names(schema: &Schema, token: u64) -> bool {
            matches!(schema, Schema::SelfRef(t) if *t == token)
                || schema.children().any(|child| names(child, token))
        }
        let ref_id = DefIx::new(5);
        let tree = rewritten(&tree, 3, ref_id);
        let resolved = tree.self_resolved(token, ref_id);
        proptest::prop_assert_eq!(resolved.is_some(), names(&tree, token));
        proptest::prop_assert_eq!(
            resolved.unwrap_or_else(|| tree.clone()),
            rewritten(&tree, token, ref_id)
        );
    }

    /// A record's fields are sorted by `str`'s own order: the byte loop
    /// `canonical_fields` compares names with answers every pair as `str::cmp`
    /// does -- names parting at any byte, a name before a longer one it
    /// begins, one name with itself, and names past the ASCII range, whose
    /// bytes order as their code points do.
    #[test]
    fn field_names_are_ordered_as_str_orders_them(
        a in "[ab\u{e9}\u{1f600}]{0,5}",
        b in "[ab\u{e9}\u{1f600}]{0,5}",
        tail in "[ab\u{e9}]{1,3}",
    ) {
        let longer = format!("{a}{tail}");
        proptest::prop_assert_eq!(crate::ir::name_order(&a, &b), a.cmp(&b));
        proptest::prop_assert_eq!(crate::ir::name_order(&a, &longer), a.cmp(&longer));
        proptest::prop_assert_eq!(crate::ir::name_order(&longer, &a), longer.cmp(&a));
        proptest::prop_assert_eq!(
            crate::ir::name_order(&a, &a),
            core::cmp::Ordering::Equal
        );
    }
}

/// The complement laws read a member the constructor flattened into the list.
///
/// A join flattens a union into its members, so `A | ~A` with `A = int | str`
/// is the list `int, str, ~(int | str)`, where no one member is `A`; a meet does
/// the same to a meet. Each folds where every member of the inner union or meet
/// is in the list and the inner schema is a set.
#[test]
fn the_complement_laws_fold_a_member_the_constructor_flattened() {
    let union = Schema::union([Schema::Int, Schema::Str]);
    assert_eq!(
        Schema::union([union.clone(), union.clone().complement()]),
        Schema::ANYTHING
    );
    assert_eq!(
        Schema::union([Schema::Bytes, union.clone(), union.clone().complement()]),
        Schema::ANYTHING,
        "a member beside the pair changes nothing"
    );
    let meet = Schema::meet([Schema::Int, Schema::Bool.complement()]);
    assert_eq!(
        Schema::meet([meet.clone(), meet.clone().complement()]),
        Schema::Nothing
    );

    // A member of the inner union missing from the list: no law, and the join
    // stands as written.
    assert!(matches!(
        Schema::union([Schema::Int, union.clone().complement()]),
        Schema::Union(_)
    ));
    // An atom construction cannot read as a set declines, as a lone class does.
    let classed = Schema::union([Schema::Int, Schema::Instance(ClassIx::new(0))]);
    assert!(matches!(
        Schema::union([classed.clone(), classed.complement()]),
        Schema::Union(_)
    ));

    // The emptiness decision reads the same law over a meet in any order, which
    // a rule may build without the constructor.
    let unordered = Schema::Intersection(
        vec![
            meet.clone().complement(),
            Schema::Int,
            Schema::Bool.complement(),
        ]
        .into(),
    );
    assert!(unordered.is_empty());
}

/// `close` after `open` takes out the region `open` freed and nothing else.
///
/// `open` writes the region no clause claims as a clause carrying every value,
/// and folds it into the clause that already carries every value: the key is
/// the claimed keys beside the complement of every claimed key. `close` takes
/// the complement out and keeps the claimed keys, so the round trip gives
/// what `close` gives beside a clause carrying another value, over a class as
/// over a kind.
#[test]
fn closing_an_opened_mapping_takes_out_only_the_region_open_freed() {
    let clause = |key: Schema, value: Schema| MapClause { key, value };
    for clauses in [
        vec![
            clause(Schema::Int, Schema::ANYTHING),
            clause(Schema::Str, Schema::Int),
        ],
        vec![
            clause(Schema::Instance(ClassIx::new(0)), Schema::ANYTHING),
            clause(Schema::Str, Schema::Int),
        ],
    ] {
        let map = Schema::keyed_map(Vec::new(), clauses);
        let opened = map.with_records_open(Openness::Open);
        assert_ne!(opened, map, "opening frees a region");
        assert_eq!(
            opened.with_records_open(Openness::Closed),
            map.with_records_open(Openness::Closed),
            "closing {opened:?} took out more or less than open freed"
        );
        assert_eq!(opened.with_records_open(Openness::Open), opened);
    }

    // Two clauses carrying every value are one clause after opening, and the
    // claimed keys stand together.
    let two = Schema::keyed_map(
        Vec::new(),
        vec![
            clause(Schema::Int, Schema::ANYTHING),
            clause(Schema::Bytes, Schema::ANYTHING),
            clause(Schema::Str, Schema::Int),
        ],
    );
    assert_eq!(
        two.with_records_open(Openness::Open)
            .with_records_open(Openness::Closed),
        Schema::keyed_map(
            Vec::new(),
            vec![
                clause(
                    Schema::union([Schema::Int, Schema::Bytes]),
                    Schema::ANYTHING
                ),
                clause(Schema::Str, Schema::Int),
            ],
        )
    );

    // Where the opened key is every key, the claimed keys are not in the term to
    // keep, and closing lands on the smaller term.
    for key in [
        Schema::union([Schema::Int, Schema::Str]),
        Schema::Instance(ClassIx::new(0)),
    ] {
        let folded = Schema::mapping(clause(key, Schema::ANYTHING));
        let opened = folded.with_records_open(Openness::Open);
        assert_eq!(
            opened,
            Schema::keyed_map(Vec::new(), vec![MapClause::top()])
        );
        assert_eq!(
            opened.with_records_open(Openness::Closed),
            Schema::keyed_map(Vec::new(), Vec::new())
        );
    }

    // The clause is recognized by its shape, whoever wrote it.
    let written = Schema::keyed_map(
        Vec::new(),
        vec![
            clause(
                Schema::union([
                    Schema::Int,
                    Schema::union([Schema::Int, Schema::Str]).complement(),
                ]),
                Schema::ANYTHING,
            ),
            clause(Schema::Str, Schema::Int),
        ],
    );
    assert_eq!(
        written.with_records_open(Openness::Closed),
        Schema::keyed_map(
            Vec::new(),
            vec![
                clause(Schema::Int, Schema::ANYTHING),
                clause(Schema::Str, Schema::Int),
            ],
        )
    );
}

/// The contractivity check enters a definition once, however many paths
/// reach it.
///
/// Each link of the chain names the one before it twice, unguarded, so a walk
/// per path is two walks of the link before per link. The small chain shows
/// the mechanism -- the definitions entered, each once -- and fails at once
/// where a definition is forgotten when its walk returns; the long one is the
/// whole of what a validator may hold, which is linear here and 2^127 walks
/// that way.
#[test]
fn a_definition_is_entered_once_however_many_paths_reach_it() {
    let chain = |length: usize| {
        let mut definitions = vec![Schema::list(SeqShape::homogeneous(Schema::Int))];
        for at in 1..length {
            let before = Schema::Ref(DefIx::new(at - 1));
            definitions.push(Schema::union([
                Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(at)))),
                Schema::meet([
                    before.clone(),
                    Schema::refine(before, vec![Constraint::MinLen(1)]),
                ]),
            ]));
        }
        definitions
    };
    let short = chain(8);
    let mut entered = Vec::new();
    let top = DefIx::new(7);
    assert!(!short[7].occurs_unguarded_within(top, Guarded::No, &short, &mut entered));
    let mut once = entered.clone();
    once.sort();
    once.dedup();
    assert_eq!(
        once.len(),
        entered.len(),
        "a definition entered twice: {entered:?}"
    );
    assert_eq!(
        entered.len(),
        7,
        "every definition below the top, each once"
    );

    let long = chain(128);
    let top = DefIx::new(127);
    assert!(!long[127].occurs_unguarded_under(top, Guarded::No, &long));
    // An unguarded occurrence at the far end is found through every link.
    let mut looped = long;
    looped[0] = Schema::Ref(top);
    assert!(looped[127].occurs_unguarded_under(top, Guarded::No, &looped));
}

// THEORY: a-node-built-alike-is-one-handle
/// Two handles of one node are equal under the order without the walk: a
/// tuple of two copies of the level below, sixty-four levels deep, is a tree of
/// `2^64` nodes held in sixty-four, and two clones of it compare at the first
/// level, where each child is the same allocation. A walk of the tree would
/// not end, so the comparison runs on a thread of its own under a deadline.
#[test]
fn two_handles_of_one_node_compare_equal_at_once() {
    let mut node = Schema::Int;
    for _ in 0..64 {
        node = Schema::tuple(SeqShape::fixed([node.clone(), node.clone()]));
    }
    let (sent, received) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let (left, right) = (node.clone(), node);
        let _ = sent.send(left.cmp(&right));
    });
    assert_eq!(
        received.recv_timeout(std::time::Duration::from_secs(10)),
        Ok(core::cmp::Ordering::Equal)
    );
}

/// The order is what asks no predicate before what asks one, then the variant's
/// place in the declaration and then the payload, as a derived comparison gives
/// those two, and it agrees with equality: over one representative of each
/// variant, and over each against a copy of itself with another payload.
#[test]
fn the_order_agrees_with_equality_over_every_variant() {
    let variants = every_variant();
    for (at, left) in variants.iter().enumerate() {
        for (other, right) in variants.iter().enumerate() {
            let order = left.cmp(right);
            assert_eq!(
                order == core::cmp::Ordering::Equal,
                left == right,
                "{left:?} and {right:?}"
            );
            assert_eq!(order, right.cmp(left).reverse(), "{left:?} and {right:?}");
            if left.variant_rank() != right.variant_rank() {
                assert_eq!(order, left.variant_rank().cmp(&right.variant_rank()));
            }
            if at == other {
                assert_eq!(order, core::cmp::Ordering::Equal);
            }
        }
    }
    let ranks: Vec<u8> = variants.iter().map(Schema::variant_rank).collect();
    let mut every: Vec<u8> = ranks.clone();
    every.sort_unstable();
    every.dedup();
    assert_eq!(
        every,
        (0..20).collect::<Vec<u8>>(),
        "a rank for each variant"
    );
}

/// A refinement of `base` by one predicate.
fn checked(base: Schema) -> Schema {
    Schema::refine(base, vec![Constraint::Predicate(PredIx::new(0))])
}

/// Schemas whose own walk runs a predicate on the value: one a node for each way
/// down to it.
fn asking() -> Vec<Schema> {
    vec![
        checked(Schema::ANYTHING),
        checked(Schema::Str),
        Schema::refine(
            Schema::Str,
            vec![
                Constraint::Predicate(PredIx::new(0)),
                Constraint::MaxLen(9),
                Constraint::Regex("a+".to_owned()),
            ],
        ),
        Schema::refine(
            Schema::union([Schema::Bytes, checked(Schema::Str)]),
            vec![Constraint::MinLen(1)],
        ),
        checked(Schema::Str).complement(),
        Schema::union([checked(Schema::Int), Schema::Ref(DefIx::new(0))]),
        Schema::meet([Schema::Str.complement(), checked(Schema::ANYTHING)]),
    ]
}

/// A schema asks a predicate where deciding a value runs one on that value. One
/// on a part of it does not count, whichever constructor holds the part, and
/// neither does one past a reference.
#[test]
fn a_schema_asks_the_predicates_its_own_value_meets() {
    for schema in asking() {
        assert!(schema.asks_a_predicate(), "{schema:?}");
    }
    let on_a_part = [
        Schema::list(SeqShape::homogeneous(checked(Schema::Int))),
        Schema::set(checked(Schema::Int)),
        Schema::mapping(MapClause {
            key: Schema::Str,
            value: checked(Schema::Int),
        }),
        Schema::refine(
            Schema::list(SeqShape::homogeneous(checked(Schema::Int))),
            vec![Constraint::MaxLen(1)],
        ),
        Schema::Union(Vec::new().into()),
    ];
    for schema in every_variant().iter().chain(&on_a_part) {
        assert!(!schema.asks_a_predicate(), "{schema:?}");
    }
}

/// Every schema asking a predicate sorts after every one asking none, so a union
/// and a meet built from the two hold it last, however they are written, and a
/// refinement holds its predicate after its other constraints.
#[test]
fn what_asks_a_predicate_is_the_last_member() {
    for silent in every_variant() {
        for asks in asking() {
            assert!(silent < asks, "{silent:?} and {asks:?}");
            assert!(asks > silent, "{silent:?} and {asks:?}");
        }
    }
    let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("a+".to_owned())]);
    let rule = checked(Schema::ANYTHING);
    for members in [
        [pattern.clone(), rule.clone()],
        [rule.clone(), pattern.clone()],
    ] {
        let Schema::Union(joined) = Schema::union(members.clone()) else {
            panic!("a union of two");
        };
        assert_eq!(*joined, [pattern.clone(), rule.clone()]);
        let Schema::Intersection(met) = Schema::meet(members) else {
            panic!("a meet of two");
        };
        assert_eq!(*met, [pattern.clone(), rule.clone()]);
    }
    let Schema::Refine { constraints, .. } = &asking()[2] else {
        panic!("a refinement");
    };
    assert_eq!(
        **constraints,
        [
            Constraint::MaxLen(9),
            Constraint::Regex("a+".to_owned()),
            Constraint::Predicate(PredIx::new(0)),
        ]
    );
}

/// One payload apart, each variant orders by the payload, and the two are
/// neither equal nor ordered alike both ways.
#[test]
fn each_variant_orders_by_its_payload() {
    let pairs = [
        (
            Schema::Literal(ConstIx::new(0)),
            Schema::Literal(ConstIx::new(1)),
        ),
        (
            Schema::Instance(ClassIx::new(0)),
            Schema::Instance(ClassIx::new(1)),
        ),
        (Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(1))),
        (Schema::SelfRef(0), Schema::SelfRef(1)),
        (
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            Schema::list(SeqShape::homogeneous(Schema::Str)),
        ),
        (
            Schema::list(SeqShape::homogeneous(Schema::Int)),
            Schema::tuple(SeqShape::homogeneous(Schema::Int)),
        ),
        (Schema::set(Schema::Int), Schema::set(Schema::Str)),
        (Schema::set(Schema::Int), Schema::frozen_set(Schema::Int)),
        (
            Schema::Complement(Arc::new(Schema::Int)),
            Schema::Complement(Arc::new(Schema::Str)),
        ),
        (
            Schema::Union(vec![Schema::Int, Schema::Str].into()),
            Schema::Union(vec![Schema::Int, Schema::Bytes].into()),
        ),
        (
            Schema::Intersection(vec![Schema::Int, Schema::Str].into()),
            Schema::Intersection(vec![Schema::Int, Schema::Bytes].into()),
        ),
        (
            Schema::Refine {
                base: Arc::new(Schema::Int),
                constraints: vec![Constraint::MinLen(1)].into(),
            },
            Schema::Refine {
                base: Arc::new(Schema::Int),
                constraints: vec![Constraint::MinLen(2)].into(),
            },
        ),
        (
            Schema::Refine {
                base: Arc::new(Schema::Int),
                constraints: vec![Constraint::MinLen(1)].into(),
            },
            Schema::Refine {
                base: Arc::new(Schema::Str),
                constraints: vec![Constraint::MinLen(1)].into(),
            },
        ),
    ];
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
    let attributes = |schema: Schema| Schema::AttrRecord {
        fields: vec![Attribute {
            name: "a".into(),
            schema,
        }]
        .into(),
    };
    let pairs = [
        pairs.as_slice(),
        &[
            (record(Schema::Int), record(Schema::Str)),
            (attributes(Schema::Int), attributes(Schema::Str)),
        ],
    ]
    .concat();
    for (low, high) in &pairs {
        assert_ne!(low, high);
        assert_eq!(
            low.cmp(high),
            high.cmp(low).reverse(),
            "{low:?} and {high:?}"
        );
        assert_ne!(
            low.cmp(high),
            core::cmp::Ordering::Equal,
            "{low:?} and {high:?}"
        );
    }
}

// THEORY: lattice-theory
/// A complement of a union is pushed to the meet of its branches' complements and one of a
/// meet to the union of its members', at every level of the unions and meets above them and
/// not inside a list. Asked of a root meet, the complement of a meet it holds stays.
#[test]
fn complements_are_pushed_to_the_atoms_they_stand_on() {
    let list = |of: Schema| Schema::list(SeqShape::homogeneous(of));
    let (a, b, c) = (list(Schema::Int), list(Schema::Str), list(Schema::Bytes));
    let not = |schema: &Schema| schema.clone().complement();
    let any = |members: &[&Schema]| Schema::union(members.iter().copied().cloned());
    let all = |members: &[&Schema]| Schema::meet(members.iter().copied().cloned());
    let (neither, apart) = (all(&[&not(&a), &not(&b)]), any(&[&not(&a), &not(&b)]));
    let (of_union, of_meet) = (not(&any(&[&a, &b])), not(&all(&[&a, &b])));
    let rows = [
        (of_union.clone(), neither.clone()),
        (of_meet.clone(), apart.clone()),
        (any(&[&c, &of_meet]), any(&[&c, &apart])),
        (not(&any(&[&c, &all(&[&a, &b])])), all(&[&not(&c), &apart])),
        (
            not(&all(&[&c, &not(&all(&[&a, &b]))])),
            any(&[&not(&c), &all(&[&a, &b])]),
        ),
    ];
    for (written, pushed) in &rows {
        assert_eq!(
            written.complements_pushed_to_atoms().as_ref(),
            Some(pushed),
            "{written:?}"
        );
        assert_eq!(
            written.complements_pushed_to_ask().as_ref(),
            Some(pushed),
            "{written:?}"
        );
        assert_eq!(list(written.clone()).complements_pushed_to_atoms(), None);
        assert_eq!(pushed.complements_pushed_to_atoms(), None, "{pushed:?}");
    }
    let (beside_union, beside_meet) = (all(&[&c, &of_union]), all(&[&c, &of_meet]));
    assert_eq!(
        beside_union.complements_pushed_to_ask(),
        Some(all(&[&c, &neither]))
    );
    assert_eq!(
        beside_meet.complements_pushed_to_atoms(),
        Some(all(&[&c, &apart]))
    );
    assert_eq!(beside_meet.complements_pushed_to_ask(), None);
}

// THEORY: lattice-theory
/// A complement of complements, and a member standing inside another of its meet or its
/// union, are read as what they denote, at any depth; a schema holding neither is left as
/// it is, and so is a member no one set answers for.
#[test]
fn complements_are_read_against_each_other() {
    let list = |of: Schema| Schema::list(SeqShape::homogeneous(of));
    let (a, b, c) = (list(Schema::Int), list(Schema::Str), list(Schema::Bytes));
    let not = |schema: &Schema| schema.clone().complement();
    let any = |members: &[&Schema]| Schema::union(members.iter().copied().cloned());
    let all = |members: &[&Schema]| Schema::meet(members.iter().copied().cloned());
    let read = |schema: &Schema| schema.complements_canceled(&|_| true);
    let rows = [
        (not(&all(&[&not(&a), &not(&b)])), any(&[&a, &b])),
        (not(&any(&[&not(&a), &not(&b)])), all(&[&a, &b])),
        (all(&[&a, &not(&all(&[&a, &b]))]), all(&[&a, &not(&b)])),
        (all(&[&a, &any(&[&not(&a), &b])]), all(&[&a, &b])),
        (all(&[&not(&a), &any(&[&a, &b])]), all(&[&not(&a), &b])),
        (any(&[&a, &not(&any(&[&a, &b]))]), any(&[&a, &not(&b)])),
        (any(&[&a, &all(&[&not(&a), &b])]), any(&[&a, &b])),
        (any(&[&not(&a), &all(&[&a, &b])]), any(&[&not(&a), &b])),
        (
            any(&[&c, &all(&[&not(&a), &any(&[&a, &b])])]),
            any(&[&c, &all(&[&not(&a), &b])]),
        ),
    ];
    for (spelled, denoted) in &rows {
        assert_eq!(read(spelled).as_ref(), Some(denoted), "{spelled:?}");
        assert_eq!(read(&list(spelled.clone())), Some(list(denoted.clone())));
        assert_eq!(read(denoted), None, "{denoted:?}");
    }
    // Two members are read beside one, one beside two, and one beside what another is read
    // as, whichever of the two is written first.
    let (first, second) = (any(&[&not(&a), &b]), any(&[&not(&a), &c]));
    assert_eq!(read(&all(&[&a, &first, &second])), Some(all(&[&a, &b, &c])));
    let both = not(&all(&[&a, &b, &c]));
    assert_eq!(read(&all(&[&a, &b, &both])), Some(all(&[&a, &b, &not(&c)])));
    for (b, c) in [(&b, &c), (&c, &b)] {
        let (without, either) = (not(&all(&[&a, b])), any(&[b, c]));
        let left = all(&[&a, &not(b), c]);
        assert_eq!(read(&all(&[&a, &without, &either])), Some(left));
    }
    // A member written twice stands beside itself nowhere.
    let written_twice = Schema::Intersection(vec![any(&[&a, &b]), any(&[&a, &b])].into());
    assert_eq!(read(&written_twice), None);
    for kept in [
        not(&all(&[&not(&a), &b])),
        all(&[&a, &any(&[&b, &c])]),
        any(&[&all(&[&a, &b]), &all(&[&a, &c])]),
        Schema::ANYTHING,
    ] {
        assert_eq!(read(&kept), None, "{kept:?}");
    }
    // `a` is a member nothing settles, so it is read beside no other and cancels with none.
    let unsettled = |schema: &Schema| schema.complements_canceled(&|known| *known != a);
    assert_eq!(unsettled(&all(&[&a, &not(&all(&[&a, &b]))])), None);
    assert_eq!(
        unsettled(&all(&[&b, &not(&all(&[&a, &b]))])),
        Some(all(&[&b, &not(&a)]))
    );
}

/// Members are read beside one another until `BESIDE_STEPS` comparisons are made, and
/// the rest of a wide schema is left as it stands.
#[test]
fn a_wide_schema_is_read_beside_itself_to_the_bound() {
    let list = |of: usize| Schema::Literal(ConstIx::new(of));
    // Each member but the first holds it and a constant of its own, and the last is the
    // one read last.
    let holding = |width: usize| {
        Schema::union(
            std::iter::once(list(0))
                .chain((1..width).map(|at| Schema::meet([list(0).complement(), kind(at)]))),
        )
    };
    let left = |width: usize| {
        let schema = holding(width);
        let read = schema.complements_canceled(&|_| true).unwrap_or(schema);
        match &read {
            Schema::Union(members) => members
                .iter()
                .filter(|member| matches!(member, Schema::Intersection(_)))
                .count(),
            other => panic!("{other:?} is no union"),
        }
    };
    assert_eq!(left(64), 0);
    let wide = left(512);
    assert!(0 < wide && wide < 511, "{wide} of 511 left");
    // A member that holds no other is compared with none.
    let beside = Schema::union((2..600).map(list).chain([holding(2)]));
    let denoted = Schema::union((2..600).map(list).chain([list(0), kind(1)]));
    assert_eq!(beside.complements_canceled(&|_| true), Some(denoted));
}

/// A set apart from every other, by `at`.
fn kind(at: usize) -> Schema {
    Schema::Instance(ClassIx::new(at))
}
