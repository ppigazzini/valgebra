use super::*;

fn violation(code: &'static str, path: Vec<PathSegment>) -> Violation {
    Violation {
        code,
        path,
        expected: "int".to_owned(),
        value_summary: "'x'".to_owned(),
    }
}

/// A walk that reports a non-member without a violation is an internal
/// invariant break, and the two profiles answer it differently on purpose: a
/// debug build traps so the break is found, and a release build degrades to a
/// well-formed error rather than panicking across the language boundary.
///
/// This pins the debug half, which is the one a test profile can observe. The
/// release half needs no case of its own: the boundary reads the first
/// violation through `split_first`, so there is no index to be wrong --
/// the degradation is what the `Option` already means.
#[test]
#[should_panic(expected = "into_pyerr needs a failure")]
fn an_empty_violation_list_trips_the_debug_assert() {
    Python::attach(|py| {
        let _ = into_pyerr(py, Vec::new(), None);
    });
}

#[test]
fn into_pyerr_maps_violations_to_the_structured_attributes() {
    Python::attach(|py| {
        // The six are built by the hooks, which the module installs on import.
        // Nothing imports the module here, so this test installs them itself --
        // through the same function, so what it reads is what a caller reads.
        install_lazy_attributes(py).expect("the hooks the module installs");
        let violations = vec![
            violation("int_type", vec![PathSegment::Key("a".into())]),
            violation("missing", vec![PathSegment::Index(2)]),
        ];
        let err = into_pyerr(py, violations, None);
        let value = err.value(py);

        // The scalar attributes mirror the first violation; the path is the
        // built tuple.
        assert_eq!(
            value.getattr("code").unwrap().extract::<String>().unwrap(),
            "int_type"
        );
        assert_eq!(
            value
                .getattr("expected")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "int"
        );
        let path: Vec<String> = value.getattr("path").unwrap().extract().unwrap();
        assert_eq!(path, vec!["a".to_owned()]);

        // `errors` carries one item per violation, in order, each with its code.
        let errors = value.getattr("errors").unwrap();
        assert_eq!(errors.len().unwrap(), 2);
        let second_code: String = errors
            .get_item(1)
            .unwrap()
            .get_item("code")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(second_code, "missing");
    });
}

/// The failures under one entry share the `str` of its key, and a path naming
/// another key at that depth has its own.
#[test]
fn the_failures_under_one_key_share_its_string() {
    Python::attach(|py| {
        install_lazy_attributes(py).expect("the hooks the module installs");
        let long: Arc<str> = "k".repeat(1_000).into();
        let other: Arc<str> = "other".into();
        let under = |key: &Arc<str>, index| {
            vec![PathSegment::Key(Arc::clone(key)), PathSegment::Index(index)]
        };
        let violations = vec![
            violation("int_type", under(&long, 0)),
            violation("int_type", under(&long, 1)),
            violation("int_type", under(&other, 0)),
            violation("int_type", under(&other, 1)),
        ];
        let errors = into_pyerr(py, violations, None)
            .value(py)
            .getattr("errors")
            .unwrap();
        let key = |at: usize| {
            errors
                .get_item(at)
                .unwrap()
                .get_item("path")
                .unwrap()
                .get_item(0)
                .unwrap()
        };
        assert!(key(0).is(key(1)));
        assert_eq!(key(0).extract::<String>().unwrap(), *long);
        assert!(key(2).is(key(3)));
        assert_eq!(key(2).extract::<String>().unwrap(), "other");
    });
}

/// Only the five builtin containers, of their exact type, are written an element at a time.
/// Every other value, one of a subclass among them, is written by its own `repr` with no
/// list of open containers kept for it.
#[test]
fn only_an_exact_container_is_written_by_its_parts() {
    Python::attach(|py| {
        for (source, by_parts) in [
            ("[]", true),
            ("{}", true),
            ("(1,)", true),
            ("{1}", true),
            ("frozenset()", true),
            ("None", false),
            ("1", false),
            ("'[]'", false),
            ("range(3)", false),
            ("__import__('collections').OrderedDict()", false),
            ("type('Row', (list,), {})()", false),
        ] {
            let source = std::ffi::CString::new(source).expect("no nul");
            let value = py.eval(&source, None, None).expect("the value evaluates");
            let read = super::summary::is_written_by_its_parts(&value);
            assert_eq!(read, by_parts, "{source:?}");
        }
    });
}

/// A summary is the first eighty characters of the value's `repr`, with `...`
/// where it has more: an element at a time for the containers, and at each way a
/// text can end at the bound or past it.
#[test]
fn a_summary_is_the_head_of_the_repr() {
    Python::attach(|py| {
        let namespace = PyDict::new(py);
        py.run(
            c"import collections
holds_itself = [1]
holds_itself.append(holds_itself)
keyed = {}
keyed['a'] = [keyed]
beside = ([],)
beside[0].append(beside)
twice = [[1]] * 2
class Row(list):
    pass
class Blank:
    def __repr__(self): return ''
",
            Some(&namespace),
            None,
        )
        .expect("the values build");
        for value in [
            "None",
            "-5",
            "\"it's\"",
            "[]",
            "[1]",
            "[1, 'a', None]",
            "()",
            "(1,)",
            "(1, 2)",
            "{}",
            "{'b': 1, 'a': (2,), None: [3]}",
            "set()",
            "{1}",
            "frozenset()",
            "frozenset({1})",
            "[[[(((1,),),)]]]",
            "holds_itself",
            "keyed",
            "beside",
            "twice",
            "Row([1, 2])",
            "[Row(range(50))]",
            "collections.OrderedDict(b=1, a=2)",
            // At the bound, one past it, and past it inside an element, a key, a
            // value and the text between two.
            "[int('1' * 78)]",
            "[int('1' * 79)]",
            "'\u{e9}' * 78",
            "'\u{e9}' * 79",
            "['\u{e9}' * 76]",
            "['\u{e9}' * 77]",
            "['x' * 60, 'y' * 60]",
            "{'x' * 60: 'y' * 60}",
            "[int('1' * 77), 5]",
            "{int('1' * 77): 5}",
            "list(range(1000))",
            "{at: at for at in range(1000)}",
            "[[]] * 1000",
            // An entry writes four characters at least, so `SUMMARY_ENTRIES` of
            // them reach the bound and end past it.
            "{Blank(): Blank() for _ in range(19)}",
            "{Blank(): Blank() for _ in range(20)}",
            "{Blank(): Blank() for _ in range(50)}",
            // Text at the bound is rendered whole, so its quote is `repr`'s.
            "'x' * 79 + \"'\"",
            "b'x' * 81",
            "bytearray(b'x' * 81)",
        ] {
            let value = py
                .eval(
                    &std::ffi::CString::new(value).expect("no nul"),
                    Some(&namespace),
                    None,
                )
                .expect("the value builds");
            let whole = value.repr().expect("a repr").to_string();
            let mut expected: String = whole.chars().take(80).collect();
            if whole.chars().count() > 80 {
                expected.push_str("...");
            }
            assert_eq!(summarize(&value).expect("a summary"), expected);
        }
    });
}

/// A set is written sorted where its members sort, and otherwise in the order it
/// holds them. Text past the bound is written in the quote of its own head.
#[test]
fn a_summary_differs_from_the_repr_by_a_sets_order_and_a_heads_quote() {
    Python::attach(|py| {
        for (value, expected) in [
            // Held as 8, 17, 2, since each stands where its last three bits say.
            ("{8, 17, 2}", "{2, 8, 17}"),
            ("frozenset('cab')", "frozenset({'a', 'b', 'c'})"),
        ] {
            let value = py
                .eval(&std::ffi::CString::new(value).expect("no nul"), None, None)
                .expect("the value builds");
            assert_eq!(summarize(&value).expect("a summary"), expected);
        }
        // The quote past the bound turns the whole text's double.
        for (value, opening) in [
            ("'x' * 80 + \"'\"", "'"),
            ("b'x' * 80 + b\"'\"", "b'"),
            ("bytearray(b'x' * 80 + b\"'\")", "bytearray(b'"),
        ] {
            let value = py
                .eval(&std::ffi::CString::new(value).expect("no nul"), None, None)
                .expect("the text builds");
            let shown = "x".repeat(80 - opening.len());
            let expected = format!("{opening}{shown}...");
            assert_eq!(summarize(&value).expect("a summary"), expected);
        }
        // 8, 17 and 2 are held in that order and sorted before `1j` refuses one.
        for value in [c"{1, 'a', None}", c"{8, 17, 2, 1j}"] {
            let mixed = py.eval(value, None, None).expect("a set");
            let whole = mixed.repr().expect("a repr").to_string();
            assert_eq!(summarize(&mixed).expect("a summary"), whole);
        }
    });
}

/// An element whose `__repr__` raises an ordinary exception cannot render, and
/// one that raises a fatal signal ends the summary, in each container and as a
/// member whose `<` raises it. An element that empties the container it stands in
/// is written all the same.
#[test]
fn a_summary_reads_an_elements_repr_once_and_carries_its_signal() {
    Python::attach(|py| {
        let namespace = PyDict::new(py);
        py.run(
            c"class Raises:
    def __init__(self, raised): self.raised = raised
    def __repr__(self): raise self.raised
class Orders(int):
    def __lt__(self, other): raise self.raised
    __hash__ = int.__hash__
    def __repr__(self): return 'o'
class Interrupts(Orders): raised = KeyboardInterrupt
class Refuses(Orders): raised = ValueError
class Empties:
    def __init__(self, holder): self.holder = holder
    def __repr__(self):
        self.holder.clear()
        return 'gone'
held = []
held += [Empties(held), 1]
keyed = {}
keyed.update({1: Empties(keyed), 2: 3})
",
            Some(&namespace),
            None,
        )
        .expect("the values build");
        let summary = |value: &str| {
            let value = py
                .eval(
                    &std::ffi::CString::new(value).expect("no nul"),
                    Some(&namespace),
                    None,
                )
                .expect("the value builds");
            summarize(&value)
        };
        for (value, expected) in [
            ("Raises(ValueError())", "<unrepresentable>"),
            ("[Raises(ValueError()), 1]", "[<unrepresentable>, 1]"),
            ("{Raises(ValueError()): 1}", "{<unrepresentable>: 1}"),
            ("{Refuses(1), Refuses(2)}", "{o, o}"),
            ("held", "[gone]"),
            ("keyed", "{1: gone, 2: 3}"),
        ] {
            assert_eq!(summary(value).expect("a summary"), expected, "{value}");
        }
        for value in [
            "Raises(KeyboardInterrupt())",
            "[1, Raises(MemoryError())]",
            "(Raises(RecursionError()),)",
            "{Raises(KeyboardInterrupt()): 1}",
            "{1: Raises(KeyboardInterrupt())}",
            "{Raises(KeyboardInterrupt())}",
            "{Interrupts(1), Interrupts(2)}",
        ] {
            let raised = summary(value).expect_err(value);
            assert!(is_fatal(&raised, py), "{value} raised {raised}");
        }
    });
}

/// A text the walk writes in a value's place is cut where a value's is, by
/// characters and not by bytes.
#[test]
fn a_text_is_cut_at_the_summary_bound() {
    for (text, expected) in [
        (String::new(), String::new()),
        ("not JSON".to_owned(), "not JSON".to_owned()),
        ("\u{e9}".repeat(80), "\u{e9}".repeat(80)),
        ("\u{e9}".repeat(81), format!("{}...", "\u{e9}".repeat(80))),
    ] {
        assert_eq!(summary::cut(&text), expected);
    }
}
