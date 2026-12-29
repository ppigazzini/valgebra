use super::*;
use pyo3::exceptions::PyTypeError;
use valgebra_core::SeqShape;

/// The reading of a builtin alias off its attributes answers what the typing
/// introspection answers, on every form it takes, and takes no other form.
#[test]
fn a_builtin_alias_reads_as_the_typing_introspection_reads_it() {
    Python::attach(|py| {
        let forms = forms(py).expect("the forms resolve");
        let module = PyModule::from_code(
            py,
            c"import collections.abc, typing\n\
              class Mine:\n\
              \x20   __class_getitem__ = classmethod(__import__('types').GenericAlias)\n\
              \x20   __metadata__ = (1,)\n\
              TAKEN = [list[int], list[list[int]], dict[str, int], tuple[int, str],\n\
              \x20        tuple[int, ...], tuple[()], set[int], frozenset[str],\n\
              \x20        int | str, int | None, list[int] | dict[str, int],\n\
              \x20        *tuple[int, ...], typing.Literal[1], typing.Literal['a', 'b']]\n\
              LEFT = [typing.List[int], typing.Dict[str, int],\n\
              \x20       typing.Annotated[int, 1], Mine[int],\n\
              \x20       collections.abc.Callable[[int], str], type[int],\n\
              \x20       collections.abc.Sequence[int], typing.Any, int, 1, 'x', None]\n",
            c"builtin_aliases.py",
            c"builtin_aliases",
        )
        .expect("the corpus compiles");
        let taken = module.getattr("TAKEN").expect("the corpus");
        for form in taken.try_iter().expect("a list") {
            let form = form.expect("an element");
            let (origin, args) = builtin_alias(&form, forms)
                .expect("the form reads")
                .expect("the form is a builtin alias");
            let asked = forms.get_origin.bind(py).call1((&form,)).expect("asked");
            assert!(origin.is(&asked), "{form:?} has another origin");
            let listed = forms.get_args.bind(py).call1((&form,)).expect("asked");
            assert!(
                args.eq(&listed).expect("two tuples compare"),
                "{form:?} has other arguments"
            );
            assert!(
                form.getattr_opt("__metadata__").expect("asked").is_none(),
                "{form:?} carries metadata"
            );
        }
        let left = module.getattr("LEFT").expect("the corpus");
        for form in left.try_iter().expect("a list") {
            let form = form.expect("an element");
            assert!(
                builtin_alias(&form, forms)
                    .expect("the form reads")
                    .is_none(),
                "{form:?} is read as a builtin alias"
            );
        }
    });
}

/// The origin read off an object's type is the one `typing` answers, and the call is
/// made only where the type does not tell: for `Annotated`'s alias, for `Generic`, for an
/// object that shows an alias's class for its own, and for one that raises when it is
/// asked its class.
#[test]
fn an_origin_read_off_the_type_is_the_one_typing_answers() {
    Python::attach(|py| {
        let forms = forms(py).expect("the forms resolve");
        let module = PyModule::from_code(
            py,
            c"import collections.abc, enum, typing\n\
              class Mine:\n\
              \x20   __class_getitem__ = classmethod(__import__('types').GenericAlias)\n\
              class Hue(enum.Enum):\n\
              \x20   RED = 1\n\
              class Shows:\n\
              \x20   __class__ = property(lambda self: type(typing.List[int]))\n\
              \x20   __origin__ = list\n\
              class Raises:\n\
              \x20   __class__ = property(lambda self: self.missing)\n\
              class Below(type(typing.List[int]), _root=True):\n\
              \x20   pass\n\
              P = typing.ParamSpec('P')\n\
              TOLD = [typing.List[int], typing.List, typing.Literal[1], list[int],\n\
              \x20       int | str, typing.Optional[int], typing.Callable[[int], str],\n\
              \x20       collections.abc.Callable[[int], str], Mine[int], P.args,\n\
              \x20       P.kwargs, typing.Final[int], typing.Unpack[tuple[int]],\n\
              \x20       Below(list, (int,)), int, Mine, Hue, Hue.RED, Mine(), P, 1, 'x',\n\
              \x20       None, ..., len, typing.Any, typing.Final, typing.TypeVar('T'),\n\
              \x20       [int], {'a': int}]\n\
              ASKED = [typing.Annotated[int, 1], typing.Generic, Shows(), Raises()]\n",
            c"origins.py",
            c"origins",
        )
        .expect("the corpus compiles");
        for (corpus, told) in [("ASKED", false), ("TOLD", true)] {
            let corpus = module.getattr(corpus).expect("the corpus");
            for form in corpus.try_iter().expect("a list") {
                let form = form.expect("an element");
                let shown = form.get_type();
                let by_type = origin_by_type(&form, forms).expect("read");
                assert_eq!(by_type.is_some(), told, "{shown:?}");
                let read = origin_of(&form, forms).expect("read");
                let asked = forms.get_origin.bind(py).call1((&form,)).expect("asked");
                assert!(read.is(&asked), "{shown:?} has another origin");
            }
        }
    });
}

#[test]
fn intern_deduplicates_by_identity() {
    Python::attach(|py| {
        let mut pool = Pool::default();
        let a = PyString::new(py, "x").into_any();

        // The same object interns to one slot.
        let first = pool.intern(&a).expect("the constant is read");
        let again = pool.intern(&a).expect("the constant is read");
        assert_eq!(first, again);
        assert_eq!(pool.items().len(), 1);

        // A distinct object takes a new slot.
        let b = PyList::empty(py).into_any();
        let second = pool.intern(&b).expect("the constant is read");
        assert_ne!(first, second);
        assert_eq!(pool.items().len(), 2);

        // Dedup is by identity, not value: a fresh equal-but-distinct object
        // gets its own slot rather than collapsing onto the first.
        let c = PyList::empty(py).into_any();
        let third = pool.intern(&c).expect("the constant is read");
        assert_ne!(second, third);
        assert_eq!(pool.items().len(), 3);
    });
}

/// Two spellings of one value are one constant in a pool read by its keys: an `int`
/// past sixty-four bits by its digits, and a value type's by its text. A value equal to
/// neither is another. Each is computed as it is read: the interpreter without the GIL holds
/// one object for a constant its code writes.
#[test]
fn equal_values_are_one_constant_in_a_pool_read_by_its_keys() {
    Python::attach(|py| {
        let read = |code: &std::ffi::CStr| py.eval(code, None, None).expect("a constant");
        for (code, other) in [
            (c"1 << int('70')", c"(1 << int('70')) + 1"),
            (c"-(1 << int('70'))", c"1 << int('70')"),
            (
                c"__import__('decimal').Decimal('1.50')",
                c"__import__('decimal').Decimal('1.51')",
            ),
        ] {
            let (one, two) = (read(code), read(code));
            assert!(!one.is(&two), "{code:?}: one object");
            let mut pool = Pool::default();
            pool.reserve(py, COMPARED + 1).expect("the keys are read");
            let slots = [&one, &two, &read(other)]
                .map(|value| pool.intern(value).expect("the constant is read"));
            assert_eq!(slots, [0, 0, 1], "{code:?}");
        }
    });
}

/// The attribute `name` of `of`, read anew.
fn method<'py>(of: &Bound<'py, PyAny>, name: &str) -> Bound<'py, PyAny> {
    of.getattr(name).expect("a method")
}

/// Two readings of one method are one constant, and two methods of one object, or one
/// method of two objects, are two: the key narrows and the methods' own `==` answers, in
/// the pool and in the keys a relation seeds it with.
#[test]
fn a_method_read_twice_is_one_constant() {
    Python::attach(|py| {
        let read = |code: &std::ffi::CStr| py.eval(code, None, None).expect("a method");
        let (one, two) = (read(c"{1}"), read(c"{1}"));
        let logger = read(c"__import__('logging').getLogger('valgebra')");
        for (owner, name, other) in [
            (&one, "__contains__", "isdisjoint"),
            (&one, "__le__", "__lt__"),
            (&logger, "isEnabledFor", "getChild"),
        ] {
            let mut pool = Pool::default();
            let slot = pool
                .intern(&method(owner, name))
                .expect("the constant is read");
            assert_eq!(
                pool.intern(&method(owner, name))
                    .expect("the constant is read"),
                slot,
                "{name}"
            );
            assert_ne!(
                pool.intern(&method(owner, other))
                    .expect("the constant is read"),
                slot,
                "{other}"
            );
            assert_eq!(
                pool.intern(&method(owner, name))
                    .expect("the constant is read"),
                slot,
                "{name}"
            );
            let items = vec![method(owner, name).unbind()];
            let keys = Arc::new(PoolKeys::of(py, &items).expect("the constants are read"));
            let mut seeded = Pool::seeded_by(items, keys);
            assert_eq!(
                seeded
                    .intern(&method(owner, name))
                    .expect("the constant is read"),
                0,
                "{name}"
            );
            assert_eq!(
                seeded
                    .intern(&method(owner, other))
                    .expect("the constant is read"),
                1,
                "{other}"
            );
        }
        let mut pool = Pool::default();
        let slot = pool
            .intern(&method(&one, "__contains__"))
            .expect("the constant is read");
        assert_ne!(
            pool.intern(&method(&two, "__contains__"))
                .expect("the constant is read"),
            slot
        );

        // Two methods under one key are told apart by their `==`, each time they are read.
        let key = || Constant::Method(0, 0);
        let (first, second) = (method(&one, "__contains__"), method(&two, "__contains__"));
        let items = vec![first.clone().unbind()];
        let seed = PoolKeys {
            keys: vec![key()],
            index: std::iter::once((key(), 0)).collect(),
        };
        let mut pool = Pool::seeded_by(items, Arc::new(seed));
        for _ in 0..2 {
            assert_eq!(pool.intern_keyed(&first, key()), 0);
            assert_eq!(pool.intern_keyed(&second, key()), 1);
        }
    });
}

/// Where [`place_definitions`] put each definition, read as a table.
fn place(inner: &[Schema], lit_map: &[usize], defs: &mut Vec<Schema>) -> Vec<Option<DefIx>> {
    let kept = lit_map.iter().enumerate().all(|(at, &to)| at == to);
    match place_definitions(inner, lit_map, kept, defs) {
        Placed::Kept => (0..inner.len()).map(|at| Some(DefIx::new(at))).collect(),
        Placed::Shifted(offset) => (offset..offset + inner.len())
            .map(|at| Some(DefIx::new(at)))
            .collect(),
        Placed::Renamed(table) => table,
    }
}

/// A composed operand is the handle it holds only where none of its indices
/// moves, and is remapped wherever one does: into a pool and a table that hold
/// nothing it is kept; behind another constant its constant moves, into an
/// empty table and into one that already holds its definition at its start,
/// and the schema and the definition follow it.
#[test]
fn a_composed_operand_is_kept_only_where_no_index_moves() {
    Python::attach(|py| {
        let first = PyString::new(py, "a").into_any();
        let other = PyString::new(py, "b").into_any();
        let itself = || Schema::Ref(DefIx::new(0));
        let named = || Schema::Literal(ConstIx::new(0));
        let inner = Validator::checked(
            Schema::union([named(), itself()]),
            vec![first.clone().unbind()],
            vec![Schema::union([
                named(),
                Schema::list(SeqShape::homogeneous(itself())),
            ])],
        )
        .expect("one definition is within every limit");
        let at_one = |schema: &Schema| schema.reindexed(&[1], DefShift::new(0));
        let body = inner.definitions.first().expect("a definition");

        let (mut pool, mut defs) = (Pool::default(), Vec::new());
        let (kept, nodes) = compose(py, &inner, &mut pool, &mut defs).expect("composes");
        assert_eq!(nodes, kept.node_count());
        assert_eq!((&kept, &defs), (&inner.schema, &inner.definitions));
        assert!(!pool.keyed, "an operand alone has no key read");
        for (constant, slot) in [(&other, 1), (&PyString::new(py, "a").into_any(), 0)] {
            assert_eq!(pool.intern(constant).expect("the constant is read"), slot);
        }
        assert!(!pool.keyed, "two constants are compared");

        // Into a pool that holds nothing and a table that holds a definition of no
        // constant, the constants stay and the definition moves.
        let (mut pool, mut defs) = (Pool::default(), vec![Schema::Int]);
        let (moved, nodes) = compose(py, &inner, &mut pool, &mut defs).expect("composes");
        assert_eq!(nodes, moved.node_count());
        assert_eq!(pool.items().len(), 1);
        let behind = |schema: &Schema| schema.reindexed(&[0], DefShift::new(1));
        assert_eq!(
            (moved, defs),
            (behind(&inner.schema), vec![Schema::Int, behind(body)])
        );

        let (mut pool, mut defs) = (Pool::default(), Vec::new());
        pool.intern(&other).expect("the constant is read");
        let (moved, nodes) = compose(py, &inner, &mut pool, &mut defs).expect("composes");
        assert_eq!(nodes, moved.node_count());
        assert_eq!((moved, defs), (at_one(&inner.schema), vec![at_one(body)]));

        let (mut pool, mut defs) = (Pool::default(), vec![at_one(body)]);
        pool.intern(&other).expect("the constant is read");
        let (moved, nodes) = compose(py, &inner, &mut pool, &mut defs).expect("composes");
        assert_eq!(nodes, moved.node_count());
        assert_eq!((moved, defs), (at_one(&inner.schema), vec![at_one(body)]));
    });
}

/// A validator counts its root's nodes as `node_count` does: read off the
/// measure `checked` takes of the root alone, its definitions left out, and
/// counted by a walk where the validator was assembled without that measure.
#[test]
fn a_validator_counts_its_root_as_node_count_does() {
    Python::attach(|py| {
        let named = PyString::new(py, "a").into_any().unbind();
        let itself = || Schema::Ref(DefIx::new(0));
        let root = Schema::union([Schema::Literal(ConstIx::new(0)), itself()]);
        let body = Schema::union([
            Schema::Literal(ConstIx::new(0)),
            Schema::list(SeqShape::homogeneous(itself())),
        ]);
        let checked =
            Validator::checked(root.clone(), vec![named.clone_ref(py)], vec![body.clone()])
                .expect("one definition is within every limit");
        let assembled = Validator::new(root.clone(), vec![named], vec![body]);
        assert_eq!(checked.root_nodes(), root.node_count());
        assert_eq!(assembled.root_nodes(), root.node_count());
    });
}

/// A definition is placed once: one the list already holds, up to a renaming
/// of the definitions, is reused where it is, its references moved with it,
/// and a new one is appended.
#[test]
fn a_definition_is_placed_once() {
    let placed = |at: &[usize]| -> Vec<Option<DefIx>> {
        at.iter().map(|&index| Some(DefIx::new(index))).collect()
    };
    // `kind | list[Ref(next)]`: a body that names a definition by index.
    let body = |kind: Schema, next: usize| {
        Schema::union([
            kind,
            Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(next)))),
        ])
    };
    let mut defs = Vec::new();

    // Into an empty list: where it starts.
    assert_eq!(place(&[Schema::Str], &[], &mut defs), placed(&[0]));
    assert_eq!(defs, vec![Schema::Str]);

    // A body that names itself is renumbered to the index it lands at.
    let own = body(Schema::Int, 0);
    assert_eq!(
        place(core::slice::from_ref(&own), &[], &mut defs),
        placed(&[1])
    );
    assert_eq!(defs, vec![Schema::Str, body(Schema::Int, 1)]);

    // The same definition again is found where it already is.
    assert_eq!(place(&[own], &[], &mut defs), placed(&[1]));
    assert_eq!(defs.len(), 2);

    // A definition that matches nowhere is appended after the last one.
    assert_eq!(place(&[Schema::Bytes], &[], &mut defs), placed(&[2]));
    assert_eq!(defs, vec![Schema::Str, body(Schema::Int, 1), Schema::Bytes]);

    // Two definitions naming each other, then the same two in the other order:
    // the second block is the first under a renaming, and nothing grows.
    let pair = [body(Schema::Int, 1), body(Schema::Bytes, 0)];
    assert_eq!(place(&pair, &[], &mut defs), placed(&[3, 4]));
    let swapped = [body(Schema::Bytes, 1), body(Schema::Int, 0)];
    assert_eq!(place(&swapped, &[], &mut defs), placed(&[4, 3]));
    assert_eq!(defs.len(), 5);

    // A block one of whose definitions is present places that one where it is
    // and appends the other, renumbered to name it.
    let half = [body(Schema::Int, 0), body(Schema::Float, 0)];
    assert_eq!(place(&half, &[], &mut defs), placed(&[1, 5]));
    assert_eq!(defs.get(5), Some(&body(Schema::Float, 1)));

    // Two it lacks are appended one after the other, each renumbered to name
    // the index the other lands at.
    let mostly_new = [
        body(Schema::Int, 0),
        body(Schema::NoneType, 2),
        body(Schema::Bool, 1),
    ];
    let mut grown = defs.clone();
    assert_eq!(place(&mostly_new, &[], &mut grown), placed(&[1, 6, 7]));
    assert_eq!(
        grown.get(6..),
        Some(&[body(Schema::NoneType, 7), body(Schema::Bool, 6)][..])
    );

    // A constant is read by the slot it is interned to: one the list's
    // definition names is that definition, and another is a new one.
    let literal = |slot: usize| Schema::Literal(ConstIx::new(slot));
    let holding = body(literal(0), 0);
    assert_eq!(
        place(core::slice::from_ref(&holding), &[3], &mut defs),
        placed(&[6])
    );
    assert_eq!(defs.get(6), Some(&body(literal(3), 6)));
    assert_eq!(
        place(core::slice::from_ref(&holding), &[3], &mut defs),
        placed(&[6])
    );
    assert_eq!(place(&[holding], &[4], &mut defs), placed(&[7]));
}

/// A block the list already holds is found at its offset without reading one
/// body inside another. A tower whose definitions each name the next, nested
/// past what a comparison holds open, is found where it is; looked for one
/// definition at a time, it would be refused at the depth bound and copied.
#[test]
fn a_block_already_held_is_found_at_its_offset() {
    let nested = |next: usize| {
        let mut body = Schema::Ref(DefIx::new(next));
        for _ in 0..130 {
            body = Schema::list(SeqShape::homogeneous(body));
        }
        body
    };
    let tower: Vec<Schema> = (0..4).map(|at| nested((at + 1) % 4)).collect();
    let placed = |start: usize| -> Vec<Option<DefIx>> {
        (start..start + 4).map(|at| Some(DefIx::new(at))).collect()
    };
    let mut defs = Vec::new();
    assert_eq!(place(&tower, &[], &mut defs), placed(0));
    assert_eq!(place(&tower, &[], &mut defs), placed(0));
    assert_eq!(defs.len(), 4);
    let mut shifted = vec![Schema::Str];
    assert_eq!(place(&tower, &[], &mut shifted), placed(1));
    assert_eq!(place(&tower, &[], &mut shifted), placed(1));
    assert_eq!(shifted.len(), 5);
}

/// A body about to be added is the held definition it equals once its
/// references to itself name that one, and none where no held one is.
#[test]
fn a_body_already_held_is_found_under_its_own_name() {
    let body = |kind: Schema, next: usize| {
        Schema::union([
            kind,
            Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(next)))),
        ])
    };
    let defs = [Schema::Str, body(Schema::Int, 1), body(Schema::Bytes, 2)];
    let at = DefIx::new(defs.len());
    assert_eq!(
        held_already(&body(Schema::Int, 3), at, &defs),
        Some(DefIx::new(1))
    );
    assert_eq!(
        held_already(&body(Schema::Bytes, 3), at, &defs),
        Some(DefIx::new(2))
    );
    assert_eq!(held_already(&body(Schema::Float, 3), at, &defs), None);
    assert_eq!(held_already(&Schema::Str, at, &defs), Some(DefIx::new(0)));
}

/// The variant a node is, by the name the enum gives it.
///
/// Exhaustive on purpose: a variant added to the IR fails to compile here
/// until the table below has a row that builds it, which is the obligation
/// that the IR is exactly as expressive as its producers, held by the
/// compiler rather than by a parse of the enum's source.
fn variant(schema: &Schema) -> &'static str {
    match schema {
        Schema::Anything(_) => "Anything",
        Schema::Nothing => "Nothing",
        Schema::NoneType => "NoneType",
        Schema::Bool => "Bool",
        Schema::Int => "Int",
        Schema::Float => "Float",
        Schema::Str => "Str",
        Schema::Bytes => "Bytes",
        Schema::Literal(_) => "Literal",
        Schema::Seq { .. } => "Seq",
        Schema::Coll { .. } => "Coll",
        Schema::KeyedMap { .. } => "KeyedMap",
        Schema::Union(_) => "Union",
        Schema::Intersection(_) => "Intersection",
        Schema::Complement(_) => "Complement",
        Schema::Instance(_) => "Instance",
        Schema::AttrRecord { .. } => "AttrRecord",
        Schema::Refine { .. } => "Refine",
        Schema::Ref(_) => "Ref",
        Schema::SelfRef(_) => "SelfRef",
    }
}

/// Every variant reachable from `schema`, following each definition once.
fn variants_reached(
    schema: &Schema,
    defs: &[Schema],
    followed: &mut Vec<usize>,
    out: &mut std::collections::BTreeSet<&'static str>,
) {
    out.insert(variant(schema));
    if let Schema::Ref(id) = schema {
        if !followed.contains(&id.get()) {
            followed.push(id.get());
            if let Some(body) = defs.get(id.get()) {
                variants_reached(body, defs, followed, out);
            }
        }
        return;
    }
    let mut descend = |child: &Schema| variants_reached(child, defs, followed, out);
    match schema {
        Schema::Seq { shape, .. } => {
            shape.prefix.iter().for_each(&mut descend);
            if let Some(tail) = &shape.tail {
                descend(tail);
            }
        }
        Schema::Coll { element, .. } => descend(element),
        Schema::KeyedMap { fields, defaults } => {
            fields.iter().for_each(|field| descend(&field.schema));
            for clause in defaults.iter() {
                descend(&clause.key);
                descend(&clause.value);
            }
        }
        Schema::Union(members) | Schema::Intersection(members) => {
            members.iter().for_each(&mut descend);
        }
        Schema::Complement(inner) => descend(inner),
        Schema::AttrRecord { fields } => fields.iter().for_each(|field| descend(&field.schema)),
        Schema::Refine { base, .. } => descend(base),
        Schema::Ref(_)
        | Schema::Anything(_)
        | Schema::Nothing
        | Schema::NoneType
        | Schema::Bool
        | Schema::Int
        | Schema::Float
        | Schema::Str
        | Schema::Bytes
        | Schema::Literal(_)
        | Schema::Instance(_)
        | Schema::SelfRef(_) => {}
    }
}

// THEORY: the-ir-matches-its-producers
/// Every variant of the IR is built by a producer, and one is built by none.
///
/// Each row is an annotation the frontend reads, or a combinator the package
/// exports, compiled through the same entry points a caller reaches; the
/// variants the compiled schema holds are collected by walking it, and the
/// union over the rows is every variant but `SelfRef`, which is the build's
/// own placeholder and is resolved before a schema is returned. The match
/// above is exhaustive, so a variant added to the enum is a compile error
/// here before it is a missing row.
#[test]
fn every_variant_is_built_by_a_producer_and_the_placeholder_by_none() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"from dataclasses import dataclass\n\
              from typing import Annotated, Any, Literal, NoReturn\n\
              class Ge:\n\
              \x20   def __init__(self, ge):\n\
              \x20       self.ge = ge\n\
              Ge.__module__ = 'annotated_types'\n\
              @dataclass\n\
              class Point:\n\
              \x20   x: int\n\
              ROWS = [\n\
              \x20   Any, NoReturn, None, bool, int, float, str, bytes,\n\
              \x20   Literal[1], list[int], set[int], dict[str, int],\n\
              \x20   int | str, Point, Annotated[int, Ge(0)],\n\
              ]\n\
              BUILDER = lambda node: int | list[node]\n",
            c"producers.py",
            c"producers",
        )
        .expect("the rows compile");
        let rows = module.getattr("ROWS").expect("the rows are defined");
        let mut reached = std::collections::BTreeSet::new();
        for row in rows
            .try_iter()
            .expect("a list")
            .map(|row| row.expect("a row"))
        {
            let mut lits = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&row, &mut lits, &mut defs)
                .unwrap_or_else(|error| panic!("{row}: {error}"));
            variants_reached(&schema, &defs, &mut Vec::new(), &mut reached);
        }
        // The two combinators the annotations cannot spell.
        let int = py.get_type::<pyo3::types::PyInt>().into_any();
        let negated = crate::complement(&int).expect("the complement builds");
        variants_reached(
            &negated.schema,
            &negated.definitions,
            &mut Vec::new(),
            &mut reached,
        );
        let builder = module.getattr("BUILDER").expect("the builder is defined");
        let fixpoint = crate::recursive(&builder).expect("the fixpoint builds");
        variants_reached(
            &fixpoint.schema,
            &fixpoint.definitions,
            &mut Vec::new(),
            &mut reached,
        );

        let every: std::collections::BTreeSet<&'static str> = [
            "Anything",
            "Nothing",
            "NoneType",
            "Bool",
            "Int",
            "Float",
            "Str",
            "Bytes",
            "Literal",
            "Seq",
            "Coll",
            "KeyedMap",
            "Union",
            "Intersection",
            "Complement",
            "Instance",
            "AttrRecord",
            "Refine",
            "Ref",
        ]
        .into_iter()
        .collect();
        assert_eq!(
            reached, every,
            "the rows reach these variants and no others"
        );
        assert!(!reached.contains("SelfRef"));
    });
}

/// Classes whose annotations `get_type_hints` hands back unchanged, and classes
/// where it changes one, each row naming which it is. `AtTheBound` and `Deep`
/// have nothing to evaluate: the first is nested as far as
/// `MAX_ANNOTATION_DEPTH` reads and the second past it. `Meta` is a
/// metaclass, whose `__mro__` holds `type` and the descriptor `type` keeps as
/// its `__annotations__`, which the call skips.
const TYPE_HINTS_CORPUS: &str = r#"
import collections.abc, dataclasses, sys, typing
from typing import Annotated, ClassVar, Generic, List, Literal, NamedTuple, Optional, TypeVar, TypedDict

class Ge:
    def __init__(self, ge):
        self.ge = ge
Ge.__module__ = "annotated_types"

T = TypeVar("T")

@dataclasses.dataclass
class Plain:
    a: int
    b: None
    c: Optional[list[int]]
    d: Annotated[int, Ge(0)]
    e: Literal["x", 1]
    f: tuple[int, ...]
    g: int | None
    h: List[Literal["q"]]
    i: Annotated[str, "meta"]

class Derived(Plain):
    j: ClassVar[int]
    a: str

class Record(TypedDict, total=False):
    a: int
    b: Annotated[int, Ge(0)]

class Pair(NamedTuple):
    a: int
    b: Optional[str] = None

@dataclasses.dataclass
class Box(Generic[T]):
    item: T
    items: list[T]

class Bare:
    pass

class Written:
    a: "int"

class Nested:
    a: dict[str, "int"]

class Referenced:
    a: Optional["Plain"]

class Called:
    a: collections.abc.Callable[[int], str]

@typing.no_type_check
class Unchecked:
    a: int

def nested(levels):
    alias = int
    for _ in range(levels):
        alias = list[alias]
    return alias

class AtTheBound:
    a: nested(64)

class Deep:
    a: nested(70)

class Meta(type):
    x: int

class Refusal(ValueError):
    reason: str

class Annotations(dict):
    pass

class Held:
    a: int

Held.__annotations__ = Annotations(Held.__annotations__)

FAST = [Plain, Derived, Record, Pair, Box, Bare, AtTheBound, Meta, Refusal, Held]
DECLINED = [Written, Nested, Referenced, Called, Unchecked, Deep]
if sys.version_info >= (3, 11):
    exec("class Unpacked:\n    a: tuple[int, *tuple[str, ...]]")
    DECLINED.append(Unpacked)
"#;

/// The annotations as written are `get_type_hints`' answer wherever the reading
/// takes them, and the reading declines every class where the call would
/// change a value.
///
/// Equal key order as well as equal values, since a record's fields keep the
/// order the hints give them. The decline half is what keeps the fast path
/// honest: a reading that took `list["int"]` would hand the builder a string
/// where the call hands it `int`.
#[test]
fn annotations_as_written_are_the_hints_get_type_hints_returns() {
    Python::attach(|py| {
        let source = std::ffi::CString::new(TYPE_HINTS_CORPUS).expect("no interior nul");
        let module =
            PyModule::from_code(py, &source, c"type_hints_corpus.py", c"type_hints_corpus")
                .expect("the corpus compiles");
        let get_type_hints = py
            .import("typing")
            .and_then(|typing| typing.getattr("get_type_hints"))
            .expect("typing.get_type_hints");
        let kwargs = PyDict::new(py);
        kwargs.set_item("include_extras", true).expect("a kwarg");
        let classes = |name: &str| {
            module
                .getattr(name)
                .expect("the row list is defined")
                .cast_into::<PyList>()
                .expect("a list")
        };
        for class in classes("FAST").iter() {
            let class = class.cast_into::<PyType>().expect("a class");
            let expected = get_type_hints
                .call((&class,), Some(&kwargs))
                .expect("get_type_hints answers");
            let read = annotations_as_written(&class)
                .expect("the reading answers")
                .unwrap_or_else(|| panic!("{class} was declined"));
            let order = |hints: &Bound<'_, PyAny>| {
                py.get_type::<PyList>()
                    .call1((hints,))
                    .expect("a list of the keys")
                    .unbind()
            };
            assert!(
                read.eq(&expected).expect("dicts compare")
                    && PyAnyMethods::eq(order(read.as_any()).bind(py), order(&expected))
                        .expect("lists compare"),
                "{class}: read {read}, get_type_hints {expected}"
            );
        }
        for class in classes("DECLINED").iter() {
            let class = class.cast_into::<PyType>().expect("a class");
            assert!(
                annotations_as_written(&class)
                    .expect("the reading answers")
                    .is_none(),
                "{class} is one the reading declines, and was read as written"
            );
        }
    });
}

/// Classes whose annotations are text, over a module that binds the names in it
/// every way evaluation finds one: `Local` in the module, `int` in the builtins
/// and shadowed by the module `hides`, `inner` in the class's own namespace,
/// `Alias` to an object that is no class, `Generic` to the class evaluation
/// refuses, and a name to nothing.
const POSTPONED_CORPUS: &str = r#"
import dataclasses, sys, types, typing
from typing import Annotated, Any, ClassVar, Final, Generic, List, NamedTuple, Optional, Protocol, TypeVar

T = TypeVar("T")
Alias = list[int]
Word = "Local"

class Meta(type):
    pass

class Local:
    pass

class Metaclassed(metaclass=Meta):
    pass

hides = types.ModuleType("postponed_hides")
sys.modules["postponed_hides"] = hides
hides.int = Local
hides.Local = int

def noted(*texts, module=__name__, bases=(), **namespace):
    notes = {f"f{at}": text for at, text in enumerate(texts)}
    return type("Noted", bases, {"__annotations__": notes, "__module__": module, **namespace})

TEXTS = [
    "int", "Local", "Metaclassed", "Alias", "Any", "T", "Word", "None", "True", "Generic", "Protocol",
    "typing", "typing.Any", "list[Local]", "Optional[int]", "int | None", "List['Local']", "'Local'",
    "ClassVar[int]", "Final[int]", "ClassVar", "Annotated[int, 'meta']", " int", "int ", "(int)", "int, str",
    "Missing", "list[Missing]", "class", "1", "", "_", "f0", "\uff49nt", "inner", "Local.x",
]
CLASSES = [noted(text) for text in TEXTS]
CLASSES += [noted(text, module="postponed_hides") for text in ("int", "Local", "str", "list[int]")]
CLASSES += [noted(text, module="postponed_unloaded") for text in ("int", "Local")]
CLASSES += [noted("inner", inner=held) for held in (Local, 1, "int")]
CLASSES += [noted("int", "Local", int=Local, Local=int)]
CLASSES += [noted("int", "list[Local]", "Local", None, int, typing.ForwardRef("Local"), list["Local"])]
Base = noted("Local", "list[int]", "str", module="postponed_hides")
CLASSES += [noted("Local", bases=(Base,)), noted("Missing", bases=(Base,)), noted(bases=(Base,))]

@dataclasses.dataclass
class Data:
    a: "int"
    b: "ClassVar[int]"
    c: "list[Local]" = dataclasses.field(default_factory=list)

class Pair(NamedTuple):
    a: "int"
    b: "Optional[Local]"

class Carries(Protocol):
    a: "Local"

@typing.no_type_check
class Unchecked:
    a: "Missing"

CLASSES += [Data, Pair, Carries, Unchecked]
if sys.version_info >= (3, 12):
    exec('''
class Own[Local]:
    a: "Local"
    b: "int"
    c: "list[Local]"
class Below[int](Own[str]):
    d: "int"
    e: "Local"
''')
    CLASSES += [Own, Below]
if sys.version_info >= (3, 14):
    import annotationlib
    held = annotationlib.ForwardRef("int")
    held.__cell__ = {"int": types.CellType(Local)}
    CLASSES += [noted(held)]
"#;

/// A class whose annotations are text is read as `typing.get_type_hints` reads
/// it: the same hints in the same order, and the same error where it raises.
#[test]
fn postponed_annotations_are_the_hints_get_type_hints_returns() {
    use super::classes::{annotations_read, resolve_type_hints};
    Python::attach(|py| {
        let source = std::ffi::CString::new(POSTPONED_CORPUS).expect("no interior nul");
        let module = PyModule::from_code(py, &source, c"postponed_corpus.py", c"postponed_corpus")
            .expect("the corpus compiles");
        py.import("sys")
            .and_then(|sys| sys.getattr("modules"))
            .and_then(|modules| modules.set_item("postponed_corpus", &module))
            .expect("the module is loaded");
        let get_type_hints = py
            .import("typing")
            .and_then(|typing| typing.getattr("get_type_hints"))
            .expect("typing.get_type_hints");
        let kwargs = PyDict::new(py);
        kwargs.set_item("include_extras", true).expect("a kwarg");
        let said = |hints: PyResult<Bound<'_, PyAny>>| match hints {
            Ok(hints) => {
                let items = hints.call_method0("items").expect("a dict");
                let items = py.get_type::<PyList>().call1((items,)).expect("a list");
                items.repr().expect("a list prints").to_string()
            }
            Err(error) => error.to_string(),
        };
        let classes = module.getattr("CLASSES").expect("the list is defined");
        for class in classes.try_iter().expect("a list") {
            let class = class
                .expect("a list ends")
                .cast_into::<PyType>()
                .expect("a class");
            let expected = said(get_type_hints.call((&class,), Some(&kwargs)));
            assert_eq!(
                said(resolve_type_hints(&class)),
                expected,
                "{:?}",
                class.getattr("__annotations__")
            );
            // The reading itself declines the class marked and the one that
            // raises, and leaves the call no other.
            let declined = !matches!(annotations_read(&class, true), Ok(Some(_)));
            let marked = class.hasattr("__no_type_check__").expect("a class answers");
            assert_eq!(
                declined,
                marked || expected.contains("Error: "),
                "{class}: {expected}"
            );
        }
    });
}

/// A postponed name is read off what binds it where that is a class `type`
/// made, and is left to be evaluated otherwise.
#[test]
fn a_postponed_name_that_is_a_class_is_not_evaluated() {
    use super::classes::class_named;
    Python::attach(|py| {
        let source = std::ffi::CString::new(POSTPONED_CORPUS).expect("no interior nul");
        let module = PyModule::from_code(py, &source, c"postponed_names.py", c"postponed_names")
            .expect("the corpus compiles");
        py.import("sys")
            .and_then(|sys| sys.getattr("modules"))
            .and_then(|modules| modules.set_item("postponed_names", &module))
            .expect("the module is loaded");
        let class = module
            .getattr("Local")
            .expect("the class is there")
            .cast_into::<PyType>()
            .expect("a class");
        let name = class.getattr("__module__").expect("a class has a module");
        for (text, wanted) in [
            ("int", Some("<class 'int'>")),
            ("Local", Some("<class 'postponed_names.Local'>")),
            ("Metaclassed", None),
            ("Alias", None),
            ("T", None),
            ("Generic", None),
            ("Missing", None),
            ("list[int]", None),
            ("1", None),
            ("", None),
        ] {
            let named = class_named(&class, &name, PyString::new(py, text).as_any())
                .expect("the lookup answers")
                .map(|named| named.to_string());
            assert_eq!(named.as_deref(), wanted, "{text}");
        }
        // A reference is its text, and one made in a function's body may hold a variable.
        for (cell, wanted) in [("None", Some("<class 'int'>")), ("{}", None)] {
            let source = format!(
                "type('Reference', (), {{'__class__': property(lambda _: typing.ForwardRef), \
                 '__forward_arg__': 'int', '__cell__': {cell}}})()"
            );
            let source = std::ffi::CString::new(source).expect("no interior nul");
            let reference = py.eval(&source, Some(&module.dict()), None);
            let named = class_named(&class, &name, &reference.expect("a reference"))
                .expect("the lookup answers")
                .map(|named| named.to_string());
            assert_eq!(named.as_deref(), wanted, "{cell}");
        }
    });
}

/// The builtin bases a class's annotations are not read from are the ones
/// that hold none on every release, and no other class is skipped.
///
/// Each named builtin reads the empty table through the call the reading
/// makes for it on this release, so skipping it moves no answer; a class of
/// the program's own, a `NamedTuple`, a `TypedDict` and `type` itself, which
/// holds the two descriptors in its namespace, are each still read.
#[test]
fn a_builtin_base_holding_no_annotations_is_not_asked_for_them() {
    use super::classes::annotates_nothing;
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"from typing import NamedTuple, TypedDict\n\
              class Plain:\n\
              \x20   a: int\n\
              class Pair(NamedTuple):\n\
              \x20   x: int\n\
              class Row(TypedDict):\n\
              \x20   a: int\n\
              import sys\n\
              if sys.version_info >= (3, 14):\n\
              \x20   from annotationlib import get_annotations as read\n\
              else:\n\
              \x20   def read(base):\n\
              \x20       return base.__dict__.get('__annotations__', {})\n\
              builtins = [object, tuple, dict, list, int, float, str, bytes, set,\n\
              \x20           frozenset, BaseException, Exception]\n\
              others = [Plain, Pair, Row, type]\n",
            c"annotated_bases.py",
            c"annotated_bases",
        )
        .expect("the module compiles");
        let read = module.getattr("read").expect("the reading");
        let listed = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .and_then(|classes| classes.try_iter()?.collect())
                .expect("the classes read")
        };
        for base in listed("builtins") {
            assert!(annotates_nothing(&base), "{base} is skipped");
            let own = read.call1((&base,)).expect("the reading answers");
            assert!(
                own.cast::<PyDict>().is_ok_and(PyDictMethods::is_empty),
                "{base} holds no annotations"
            );
        }
        for class in listed("others") {
            assert!(!annotates_nothing(&class), "{class} is read");
        }
    });
}

/// The classes `instance_of` reads, one per arm: the two that declare fields,
/// the two shapes that look like a named tuple and are not, the classes the
/// class step already reads as their atom, and the two it refuses.
const INSTANCE_OF_CORPUS: &str = r#"
import dataclasses, enum
from typing import NamedTuple, Protocol, TypedDict

@dataclasses.dataclass
class Box:
    a: int

class Pair(NamedTuple):
    x: int

class Row(tuple):
    pass

class Fielded:
    _fields = ("a",)

class Plain:
    a: int

class Color(enum.Enum):
    RED = 1

class Record(TypedDict):
    a: int

class HasA(Protocol):
    a: int
"#;

/// `instance_of` reads a class alone: a dataclass and a named tuple are their
/// atom where `Validator` meets it with the fields, every other class is the
/// node `Validator` builds, and a `TypedDict`, a `Protocol` and anything that
/// is not a class are refused.
#[test]
fn instance_of_reads_the_class_alone() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            &std::ffi::CString::new(INSTANCE_OF_CORPUS).expect("no interior NUL"),
            c"instance_of_reads_the_class_alone.py",
            c"instance_of_reads_the_class_alone",
        )
        .expect("the corpus compiles");
        let class = |name: &str| module.getattr(name).expect("the corpus defines it");
        let declared = |class: &Bound<'_, PyAny>| {
            build_schema(class, &mut Pool::default(), &mut Vec::new()).expect("it builds")
        };

        for name in ["Box", "Pair"] {
            let built = crate::instance_of(&class(name)).expect("a class");
            assert!(matches!(built.schema, Schema::Instance(_)), "{name}");
            assert!(
                matches!(declared(&class(name)), Schema::Intersection(_)),
                "{name}"
            );
        }
        // A tuple subclass carrying no `_fields`, and a `_fields` on a class that
        // is no tuple: neither declares fields, so each is the class step's atom.
        for name in ["Row", "Fielded", "Plain", "Color"] {
            let built = crate::instance_of(&class(name)).expect("a class");
            assert!(matches!(built.schema, Schema::Instance(_)), "{name}");
            assert_eq!(built.schema, declared(&class(name)), "{name}");
        }
        let int = py.get_type::<PyInt>().into_any();
        assert_eq!(
            crate::instance_of(&int).expect("a class").schema,
            Schema::Int
        );
        // `Any` is a class, and its class alone is the top whether or not
        // `typing_extensions`, whose copy it is, has been loaded.
        let any = py
            .import("typing")
            .and_then(|typing| typing.getattr("Any"))
            .expect("typing has Any");
        assert!(any.is_instance_of::<PyType>(), "`Any` is a class");
        assert_eq!(
            crate::instance_of(&any).expect("a class").schema,
            Schema::ANY
        );

        for (name, says) in [("Record", "is a TypedDict"), ("HasA", "is a Protocol")] {
            let Err(error) = crate::instance_of(&class(name)) else {
                panic!("{name} was read as a class alone");
            };
            assert!(error.is_instance_of::<PyTypeError>(py), "{name}");
            assert!(error.to_string().contains(says), "{name}: {error}");
        }
        let validator = Bound::new(py, crate::instance_of(&int).expect("a class"))
            .expect("it binds")
            .into_any();
        let three = 3_i32.into_pyobject(py).expect("an int").into_any();
        for (value, says) in [(&validator, "the validator int"), (&three, " 3 ")] {
            let Err(error) = crate::instance_of(value) else {
                panic!("{value} was read as a class");
            };
            assert!(error.is_instance_of::<PyTypeError>(py));
            assert!(error.to_string().contains(says), "{error}");
        }
    });
}

/// The atom of a class that declares fields prints as the call that builds it,
/// since its name alone builds the class met with the fields; every other atom
/// prints as the name.
#[test]
fn the_atom_of_a_class_with_fields_prints_as_instance_of() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            &std::ffi::CString::new(INSTANCE_OF_CORPUS).expect("no interior NUL"),
            c"the_atom_of_a_class_with_fields_prints_as_instance_of.py",
            c"the_atom_of_a_class_with_fields_prints_as_instance_of",
        )
        .expect("the corpus compiles");
        for (name, printed) in [
            ("Box", "instance_of(Box)"),
            ("Pair", "instance_of(Pair)"),
            ("Row", "Row"),
            ("Plain", "Plain"),
        ] {
            let class = module.getattr(name).expect("the corpus defines it");
            let built =
                Bound::new(py, crate::instance_of(&class).expect("a class")).expect("it binds");
            assert_eq!(built.repr().expect("it renders").to_string(), printed);
        }
    });
}

/// A `Final[T]` field of a dataclass holds a `T`: the qualifier says the name is
/// not rebound, and the field is read through it. A field whose hint has an
/// origin other than `Final` is read as written, and a bare `Final` names no
/// type and is refused.
#[test]
fn a_final_field_of_a_dataclass_is_read_as_its_type() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import dataclasses\n\
              from typing import Final\n\
              @dataclasses.dataclass\n\
              class Fixed:\n\
              \x20   a: Final[int] = 1\n\
              @dataclasses.dataclass\n\
              class Listed:\n\
              \x20   a: list[int]\n\
              @dataclasses.dataclass\n\
              class Bare:\n\
              \x20   a: Final = 1\n",
            c"a_final_field_of_a_dataclass_is_read_as_its_type.py",
            c"a_final_field_of_a_dataclass_is_read_as_its_type",
        )
        .expect("the corpus compiles");
        let field = |name: &str| {
            let class = module.getattr(name).expect("the corpus defines it");
            let schema = build_schema(&class, &mut Pool::default(), &mut Vec::new())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let Schema::Intersection(members) = schema else {
                panic!("{name} is not a class met with its fields: {schema:?}");
            };
            members
                .iter()
                .find_map(|member| match member {
                    Schema::AttrRecord { fields } => Some(fields[0].schema.clone()),
                    _ => None,
                })
                .expect("a record of the fields")
        };
        assert_eq!(field("Fixed"), Schema::Int);
        assert!(matches!(field("Listed"), Schema::Seq { .. }));
        let bare = module.getattr("Bare").expect("the corpus defines it");
        assert!(build_schema(&bare, &mut Pool::default(), &mut Vec::new()).is_err());
    });
}

/// A corpus module whose names are the annotations a test builds, named for its
/// test so two tests never share one.
fn corpus<'py>(py: Python<'py>, test: &str, code: &str) -> Bound<'py, PyModule> {
    let file = std::ffi::CString::new(format!("{test}.py")).expect("a module name");
    let name = std::ffi::CString::new(test).expect("a module name");
    let code = std::ffi::CString::new(code).expect("a module body");
    PyModule::from_code(py, &code, &file, &name).expect("the corpus compiles")
}

/// The nodes the schema the frontend builds from the corpus name `annotation`
/// spans, or the refusal it met.
fn held(module: &Bound<'_, PyModule>, annotation: &str) -> Result<usize, String> {
    let annotation = module.getattr(annotation).expect("the corpus defines it");
    build_schema(&annotation, &mut Pool::default(), &mut Vec::new())
        .map(|schema| schema.node_count())
        .map_err(|refusal| refusal.to_string())
}

/// What `Validator::checked` makes of the schema the frontend builds from the
/// corpus name `annotation`: the nodes it spans, or the refusal either met.
fn checked(module: &Bound<'_, PyModule>, annotation: &str) -> Result<usize, String> {
    let annotation = module.getattr(annotation).expect("the corpus defines it");
    let mut pool = Pool::default();
    let mut defs = Vec::new();
    build_schema(&annotation, &mut pool, &mut defs)
        .and_then(|schema| Validator::checked(schema, pool.into_items(), defs))
        .map(|validator| validator.schema.node_count())
        .map_err(|refusal| refusal.to_string())
}

/// An annotation spanning the node bound builds, twice in a row.
///
/// A flat `tuple` of `n` `int`s spans `n + 1` nodes and counts `n` while it is
/// read, its leaves. The outermost descent leaves nothing counted, so a build
/// starts from an empty count whatever the one before it built.
#[test]
fn an_annotation_at_the_node_bound_builds() {
    Python::attach(|py| {
        let test = "an_annotation_at_the_node_bound_builds";
        let module = corpus(
            py,
            test,
            &format!("at_the_bound = tuple[(int,) * {}]\n", MAX_SCHEMA_NODES - 1),
        );
        for _ in 0..2 {
            assert_eq!(held(&module, "at_the_bound"), Ok(MAX_SCHEMA_NODES));
            assert_eq!(checked(&module, "at_the_bound"), Ok(MAX_SCHEMA_NODES));
        }
    });
}

/// The descent after the one that passes the bound is refused, and a build
/// passing it at its last step is refused by `Validator::checked`.
///
/// One `int` past the bound's count of leaves, the tuple has no descent left
/// to refuse it, and the frontend hands back what it built; one more, and that
/// descent refuses, with the count it found.
#[test]
fn the_descent_after_the_bound_refuses_and_the_last_is_checked() {
    Python::attach(|py| {
        let test = "the_descent_after_the_bound_refuses_and_the_last_is_checked";
        let module = corpus(
            py,
            test,
            &format!(
                "last = tuple[(int,) * {}]\nafter = tuple[(int,) * {}]\n",
                MAX_SCHEMA_NODES + 1,
                MAX_SCHEMA_NODES + 2,
            ),
        );
        assert_eq!(held(&module, "last"), Ok(MAX_SCHEMA_NODES + 2));
        let refusal = checked(&module, "last").expect_err("past the bound");
        assert!(refusal.contains("spans 100002 nodes"), "{refusal}");
        let refusal = held(&module, "after").expect_err("past the bound");
        assert!(refusal.contains("counts 100001 nodes"), "{refusal}");
        // A refused build leaves nothing counted either: the thread builds the
        // next annotation from an empty count and the depth it started at.
        assert_eq!(held(&module, "last"), Ok(MAX_SCHEMA_NODES + 2));
    });
}

/// The parts a build holds count together before their parent is built from
/// them.
///
/// A part of 40,000 nodes named twice fits; named three times, the build is
/// refused at the descent after the leaf that passes the bound, before the
/// tuple holding them is built.
#[test]
fn the_parts_a_build_holds_count_together() {
    Python::attach(|py| {
        let test = "the_parts_a_build_holds_count_together";
        let module = corpus(
            py,
            test,
            "part = tuple[(int,) * 39_999]\n\
             twice = tuple[part, part]\n\
             three_times = tuple[part, part, part]\n",
        );
        assert_eq!(held(&module, "twice"), Ok(80_001));
        let refusal = held(&module, "three_times").expect_err("past the bound");
        assert!(refusal.contains("counts 100001 nodes"), "{refusal}");
    });
}

/// A named tuple's fields are read once, as the positions they lay out, so a
/// build of named tuples counts what it builds.
///
/// The class is its `isinstance` atom met with the tuple of its positions;
/// the record of its attributes says the same of the same values and is not
/// built beside it. Built and dropped, that record would count all the same,
/// because the node guard holds every node a build has read: sixty uses of a
/// thousand-field named tuple span about sixty thousand nodes and would count
/// twice that, past the bound a schema of their size is under.
#[test]
fn a_named_tuple_is_read_once_and_counted_once() {
    Python::attach(|py| {
        let test = "a_named_tuple_is_read_once_and_counted_once";
        let module = corpus(
            py,
            test,
            "from typing import NamedTuple\n\
             Wide = NamedTuple('Wide', [(f'f{i}', int) for i in range(1000)])\n\
             sixty = tuple[(Wide,) * 60]\n",
        );
        let spans = 1 + 60 * (1 + 1 + 1 + 1000);
        assert!(spans < MAX_SCHEMA_NODES && 2 * spans > MAX_SCHEMA_NODES);
        assert_eq!(
            held(&module, "Wide"),
            Ok(1003),
            "the class met with its positions"
        );
        assert_eq!(held(&module, "sixty"), Ok(spans));
        assert_eq!(checked(&module, "sixty"), Ok(spans));
    });
}

/// A class named from many places is refused at the node bound rather than
/// built whole.
///
/// Four records a level, each holding the union of the level below: the
/// classes are a graph of four a level, and the schema is a tree whose size
/// multiplies by four each level -- 436,901 nodes at eight, 134 million at
/// twelve. Held as it is read, the build is refused a step past the bound. Six
/// levels fit. Eight rather than twelve, so that a mutant that stops the count
/// builds the tree it names and fails, rather than outlasting the sweep;
/// `tests/test_adversarial_bounds.py` reads twelve in a child process.
#[test]
fn a_class_named_from_many_places_is_refused_before_it_is_built() {
    Python::attach(|py| {
        let test = "a_class_named_from_many_places_is_refused_before_it_is_built";
        let module = corpus(
            py,
            test,
            "from typing import Literal, TypedDict\n\
             def levels(depth):\n\
             \x20   below = int\n\
             \x20   for level in range(depth):\n\
             \x20       tagged = [TypedDict(f'L{level}{tag}', {'type': Literal[tag], 'left': below}) for tag in 'abcd']\n\
             \x20       below = tagged[0] | tagged[1] | tagged[2] | tagged[3]\n\
             \x20   return below\n\
             six = levels(6)\n\
             eight = levels(8)\n",
        );
        assert!(checked(&module, "six").is_ok_and(|nodes| nodes <= MAX_SCHEMA_NODES));
        let refusal = held(&module, "eight").expect_err("past the bound");
        assert!(refusal.contains("schema is too large"), "{refusal}");
    });
}

/// A compiled validator named in an annotation counts every node of its
/// schema.
///
/// It is one descent however large its schema: a `tuple` of 59,999 `int`s is
/// 60,000 nodes in one step, so naming it twice counts 120,000, which the next
/// descent finds past the bound.
#[test]
fn a_compiled_validator_counts_every_node_it_brings() {
    Python::attach(|py| {
        let test = "a_compiled_validator_counts_every_node_it_brings";
        let module = corpus(py, test, "");
        let part = Validator::new(
            Schema::tuple(SeqShape::fixed(vec![Schema::Int; 59_999])),
            Vec::new(),
            Vec::new(),
        );
        module
            .add("part", Py::new(py, part).expect("a validator object"))
            .expect("the corpus takes it");
        py.run(
            c"twice = tuple[part, part]\nthen_more = tuple[part, part, int]",
            Some(&module.dict()),
            None,
        )
        .expect("the annotations are written");
        assert_eq!(held(&module, "part"), Ok(60_000));
        assert_eq!(held(&module, "twice"), Ok(120_001));
        let refusal = held(&module, "then_more").expect_err("past the bound");
        assert!(refusal.contains("counts 120000 nodes"), "{refusal}");
    });
}

/// A part a fold drops still counts toward the union that dropped it.
///
/// A union counts its members' leaves, read without walking what the union
/// folded them into: `Union[part, Any]` is the top, one node, and the 99,998
/// leaves of the part it absorbed are counted all the same -- which is what
/// lets a result built from parts be counted without a pass over it.
#[test]
fn a_part_a_fold_drops_still_counts_toward_the_union_that_dropped_it() {
    Python::attach(|py| {
        let test = "a_part_a_fold_drops_still_counts_toward_the_union_that_dropped_it";
        let module = corpus(
            py,
            test,
            "from typing import Any, Union\n\
             part = tuple[(int,) * 99_998]\n\
             absorbed = Union[part, Any]\n\
             beside = tuple[absorbed, int, int, int]\n",
        );
        assert_eq!(held(&module, "absorbed"), Ok(1));
        let refusal = held(&module, "beside").expect_err("counted with its part");
        assert!(refusal.contains("counts 100001 nodes"), "{refusal}");
    });
}

/// A `Literal`'s constant is read without a descent and counted as the leaf it
/// is, whether it is a scalar, a member of an enumeration or an object the
/// `Literal` alone names.
///
/// Two to a `Literal`, so 50,001 of them count 100,002, which the descent into
/// the next one refuses.
#[test]
fn a_constant_counts_as_the_leaf_it_is() {
    Python::attach(|py| {
        let test = "a_constant_counts_as_the_leaf_it_is";
        let module = corpus(
            py,
            test,
            "import enum\n\
             from typing import Literal\n\
             E = enum.Enum('E', ['A', 'B'])\n\
             scalars = tuple[(Literal['a', 'b'],) * 50_002]\n\
             members = tuple[(Literal[E.A, E.B],) * 50_002]\n\
             objects = tuple[(Literal[abs, len],) * 50_002]\n",
        );
        for name in ["scalars", "members", "objects"] {
            let refusal = held(&module, name).expect_err("past the bound");
            assert!(refusal.contains("counts 100002 nodes"), "{name}: {refusal}");
        }
    });
}

/// Past as many descents as the bound, a container above a leaf counts too.
///
/// `list[int]` is two nodes and one leaf, so a part of 30,000 of them counts
/// half of what it spans while the build is small. Three such parts span
/// 180,003 nodes and 90,000 leaves; the build passes as many descents as the
/// bound in the second, walks each result after, and is refused in the third,
/// where a count of leaves alone stays under the bound and hands back a schema
/// past it.
#[test]
fn a_chain_of_containers_is_counted_once_the_build_is_large() {
    Python::attach(|py| {
        let test = "a_chain_of_containers_is_counted_once_the_build_is_large";
        let module = corpus(
            py,
            test,
            "part = tuple[(list[int],) * 30_000]\n\
             three = tuple[part, part, part, int]\n",
        );
        assert_eq!(held(&module, "part"), Ok(60_001));
        let refusal = held(&module, "three").expect_err("past the bound");
        assert!(refusal.contains("schema is too large"), "{refusal}");
    });
}

/// The count turns exact at the descent after the bound's number of descents,
/// and not at the one that reaches it.
///
/// The union below is the hundred-thousandth descent of its build: it counts
/// its parts, though it folds them into `Any`, and the `int` after it finds the
/// build past the bound. Its parts are the descents after, so they are walked,
/// and walking the union too would count the one node it is.
#[test]
fn the_count_turns_exact_at_the_descent_past_the_bounds_count_of_descents() {
    Python::attach(|py| {
        let test = "the_count_turns_exact_at_the_descent_past_the_bounds_count_of_descents";
        let module = corpus(
            py,
            test,
            &format!(
                "from typing import Any, Union\n\
                 build = tuple[(int,) * {} + (Union[tuple[int], Any], int)]\n",
                MAX_SCHEMA_NODES - 2,
            ),
        );
        let refusal = held(&module, "build").expect_err("past the bound");
        assert!(refusal.contains("counts 100001 nodes"), "{refusal}");
    });
}
