//! Render a compiled schema back to a readable annotation/combinator string.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::iter;
use std::mem::{Discriminant, discriminant, replace};
use std::ops::RangeInclusive;

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyFloat, PyInt, PyString, PyType};
use pyo3::{PyTypeCheck, PyTypeInfo};
use rustc_hash::FxHashSet;
use valgebra_core::{
    Attribute, ClassIx, CollKind, Constraint, DefIx, Field, MapClause, Schema, SeqKind, Spelling,
};

use crate::build::{Pool, build_root, declares_fields, declares_of_kind};
use crate::equality::{Side, subtrees_equal};
use crate::errors::{UNREPRESENTABLE, class_label, stored, unless_fatal};
use crate::oracle::keeps;
use crate::validator::MAX_SCHEMA_DEPTH;

/// The deepest a schema unfolds in a render, counted in its nodes.
///
/// A definition written out at each reference nests inside the one that names
/// it, so a chain of definitions nests deeper than any one tree may
/// ([`MAX_SCHEMA_DEPTH`]), and Python's own parser refuses a text of more than
/// 200 brackets one inside the other: past that a render reads back as nothing.
/// A node opens at most three brackets for two, as `Annotated[Validator({` does
/// for a refinement and its record, so a render as deep as one tree may be keeps
/// under 200. Past this the schema prints as [`least`] writes it. The bound is also
/// the native frames [`Writer`] descends, one per definition open.
const MAX_RENDER_DEPTH: usize = MAX_SCHEMA_DEPTH;

/// The most text a render writes again, in bytes, each definition's first
/// writing apart.
///
/// A definition written out at each reference is written once per path to it,
/// and the paths double with every definition that names the last one twice:
/// twenty-one such links, a hundred bytes each, are two hundred megabytes. What
/// is counted is the text, not the nodes, since a constant prints whole and one
/// long pattern named a thousand times is a thousand copies of it. Past this
/// the schema prints as [`least`] writes it, each definition once.
const MAX_REPEATED_TEXT: usize = 1 << 20;

/// What the renderer prints where it has no expression to give: for a `Ref`
/// naming no definition, and for the transient self-reference a validator holds
/// only while `recursive` builds it.
///
/// Not an ellipsis. A render either re-parses to the schema it came from or
/// names what it cannot spell -- a class by its name, a predicate as
/// `Predicate(...)`, a constant in angle brackets where its `repr` is not an
/// expression of it -- and `...` is valid Python inside a subscript, so one
/// standing for a schema would parse and build a *different* validator with
/// nothing to say so. This form is a syntax error wherever it lands.
/// `tuple[T, ...]` is unrelated: that ellipsis is the annotation's own spelling
/// and rebuilds exactly.
const GAVE_UP: &str = "<...>";

/// The marks a tree is printed with, for what is known only once every
/// definition is printed: where a reference stands, the order of a run of
/// members that holds one, and the name of a binder.
///
/// Control characters, because a printed name or repr is the one place either
/// can come from, and there each is written after an [`ESCAPE`] ([`outside`]).
///
/// A reference: the definition's place and the depth it stands at follow, a
/// [`numeral`] each.
const REFERENCE: char = '\u{1}';
/// A binder, its number up to [`BINDER_END`].
const BINDER: char = '\u{2}';
const BINDER_END: char = '\u{3}';
/// A run of members to be put in order, each between two [`ITEM`]s.
const RUN: char = '\u{4}';
const ITEM: char = '\u{5}';
const RUN_END: char = '\u{6}';
/// The character after it is text.
const ESCAPE: char = '\u{7}';

/// The character that stands for zero in a reference.
const ZERO: char = '\u{100}';

/// Every mark. Each is one byte, which no other character's encoding holds, so a
/// text is searched for them by the byte ([`marked_at`]).
const MARKS: RangeInclusive<char> = REFERENCE..=ESCAPE;

/// Render a schema back to the annotation/combinator expression that produces
/// it.
///
/// A recursive `Ref` renders as the `recursive` call that builds it, with the
/// back edge as the lambda's own parameter, so the printed form is finite *and*
/// rebuilds the schema. A definition named twice is written out twice, since an
/// expression has no other way to say it; where that would nest past
/// [`MAX_RENDER_DEPTH`] or repeat more than [`MAX_REPEATED_TEXT`], each
/// definition is written once, under a name ([`least`]).
///
/// Each tree is printed once, whichever form is written: what a class or a
/// constant prints by is asked once per place it holds in the schema, and the
/// form is put together from the printed text.
///
/// A constant or a class is printed by its own `__repr__` or `__name__`, and a
/// fatal signal one of them raises propagates, as it does from every other
/// question valgebra asks of user code.
pub(crate) fn render(
    py: Python<'_>,
    schema: &Schema,
    pool: &[Py<PyAny>],
    defs: &[Schema],
) -> PyResult<String> {
    let whole = printed(py, schema, pool, defs)?;
    let (root, bodies, _) = &whole;
    let mut text = String::with_capacity(root.text.len());
    if !Writer::new(bodies, None).write(root, 0, &mut text) {
        text = least(py, schema, pool, defs, whole)?;
    }
    name_binders(py, text)
}

/// A schema printed, its definitions in the order it reaches them, and which those are.
type Whole = (Printed, Vec<Printed>, Reached);

fn printed(
    py: Python<'_>,
    schema: &Schema,
    pool: &[Py<PyAny>],
    defs: &[Schema],
) -> PyResult<Whole> {
    let reached = Reached::default();
    let root = Printed::of(py, schema, pool, defs, &reached)?;
    let mut bodies = Vec::new();
    while let Some(id) = reached.definition(bodies.len()) {
        bodies.push(match defs.get(id.get()) {
            Some(body) => Printed::of(py, body, pool, defs, &reached)?,
            None => Printed {
                text: GAVE_UP.to_owned(),
                height: 0,
            },
        });
    }
    Ok((root, bodies, reached))
}

/// The definitions a render has met, each at the place its references are
/// marked with, and how deep the tree being printed has gone.
#[derive(Default)]
struct Reached {
    definitions: RefCell<Vec<DefIx>>,
    deepest: Cell<usize>,
}

impl Reached {
    fn definition(&self, place: usize) -> Option<DefIx> {
        self.definitions.borrow().get(place).copied()
    }

    /// The mark of a reference to `id` standing at `depth`.
    fn mark(&self, id: DefIx, depth: usize) -> String {
        let mut definitions = self.definitions.borrow_mut();
        let place = definitions
            .iter()
            .position(|met| *met == id)
            .unwrap_or(definitions.len());
        if place == definitions.len() {
            definitions.push(id);
        }
        String::from_iter([REFERENCE, numeral(place), numeral(depth)])
    }
}

/// One tree printed, its references marked, and the depth of its deepest node.
struct Printed {
    text: String,
    height: usize,
}

impl Printed {
    fn of(
        py: Python<'_>,
        tree: &Schema,
        pool: &[Py<PyAny>],
        defs: &[Schema],
        reached: &Reached,
    ) -> PyResult<Self> {
        reached.deepest.set(0);
        let text = render_at(py, tree, pool, defs, reached, 0)?;
        Ok(Self {
            text,
            height: reached.deepest.get(),
        })
    }
}

/// What writes a printed tree out: a reference as the name its definition has,
/// or as the definition itself, and a run of members in reading order.
struct Writer<'a> {
    bodies: &'a [Printed],
    /// The number each definition is named by, or none where each is written
    /// out at its references.
    names: Option<&'a [usize]>,
    /// The definitions being written out, each inside the one before it.
    open: Vec<usize>,
    /// Which have been written, and how much text has been written again.
    written: Vec<bool>,
    repeated: usize,
}

impl<'a> Writer<'a> {
    fn new(bodies: &'a [Printed], names: Option<&'a [usize]>) -> Self {
        Self {
            bodies,
            names,
            open: Vec::new(),
            written: vec![false; bodies.len()],
            repeated: 0,
        }
    }

    /// Write `tree`, which stands at `depth`, and whether it is whole: past a
    /// bound the writer stops where it is.
    ///
    /// Which side of the bounds a schema falls on is a property of the schema,
    /// not of the order its definitions are met in: each writing of a
    /// definition but its first adds that definition's own text, whichever of
    /// them came first.
    fn write(&mut self, tree: &Printed, depth: usize, out: &mut String) -> bool {
        if depth + tree.height > MAX_RENDER_DEPTH || self.repeated > MAX_REPEATED_TEXT {
            return false;
        }
        // Where each item of the runs being written starts and ends in `out`.
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut rest = tree.text.as_str();
        while let Some((before, mark, after)) = split_mark(rest) {
            out.push_str(before);
            rest = after;
            match mark {
                REFERENCE => {
                    let Some((place, at, after)) = reference(after) else {
                        return false;
                    };
                    rest = after;
                    if !self.refer(place, depth + at, out) {
                        return false;
                    }
                }
                RUN => runs.push(Vec::new()),
                ITEM => {
                    if let Some(run) = runs.last_mut() {
                        run.push(out.len());
                    }
                }
                RUN_END => {
                    let run = runs.pop().unwrap_or_default();
                    order_run(out, &run);
                }
                _ => {
                    out.push(mark);
                    let mut text = after.chars();
                    out.extend(text.next());
                    rest = text.as_str();
                }
            }
        }
        out.push_str(rest);
        true
    }

    /// Write the definition at `place`, referred to at `depth`.
    fn refer(&mut self, place: usize, depth: usize, out: &mut String) -> bool {
        let named = match self.names {
            Some(names) => names.get(place).copied(),
            // A back edge into a definition being written is its lambda's own
            // parameter, which is what makes the form finite.
            None => self.open.iter().position(|open| *open == place),
        };
        if let Some(number) = named {
            out.push_str(&binder_mark(number));
            return true;
        }
        let (Some(body), Some(written)) = (self.bodies.get(place), self.written.get_mut(place))
        else {
            return false;
        };
        if replace(written, true) {
            self.repeated += body.text.len();
        }
        let mark = binder_mark(self.open.len());
        let _ = write!(out, "recursive(lambda {mark}: ");
        self.open.push(place);
        let whole = self.write(body, depth + 1, out);
        self.open.pop();
        out.push(')');
        whole
    }
}

/// Where the first mark of `text` stands.
fn marked_at(text: &str) -> Option<usize> {
    text.bytes()
        .position(|byte| MARKS.contains(&char::from(byte)))
}

/// The text before the first mark of `text`, the mark, and the text after it.
fn split_mark(text: &str) -> Option<(&str, char, &str)> {
    let (before, from) = text.split_at_checked(marked_at(text)?)?;
    let mut after = from.chars();
    let mark = after.next()?;
    Some((before, mark, after.as_str()))
}

/// Whether a printed tree holds a reference: a mark no [`ESCAPE`] stands before,
/// which would make it a character of a printed name or repr.
fn refers(mut text: &str) -> bool {
    while let Some((_, mark, after)) = split_mark(text) {
        if mark == REFERENCE {
            return true;
        }
        let mut rest = after.chars();
        if mark == ESCAPE {
            rest.next();
        }
        text = rest.as_str();
    }
    false
}

/// `number` as one character, of two bytes for every place and depth a
/// validator's bounds leave: a body is then as long under any numbering of the
/// definitions, and its length is what [`MAX_REPEATED_TEXT`] counts.
fn numeral(number: usize) -> char {
    u32::try_from(number)
        .ok()
        .and_then(|number| char::from_u32(u32::from(ZERO) + number))
        .unwrap_or(char::REPLACEMENT_CHARACTER)
}

/// The place and the depth a reference's mark holds, and the text after it.
fn reference(text: &str) -> Option<(usize, usize, &str)> {
    let mut after = text.chars();
    let mut number =
        || usize::try_from(u32::from(after.next()?).checked_sub(u32::from(ZERO))?).ok();
    let (place, depth) = (number()?, number()?);
    Some((place, depth, after.as_str()))
}

/// The mark of the binder numbered `number`.
fn binder_mark(number: usize) -> String {
    format!("{BINDER}{number}{BINDER_END}")
}

/// Sort a run of items at the end of `out`, given where each starts and ends.
fn order_run(out: &mut String, bounds: &[usize]) {
    let Some(start) = bounds.first().copied() else {
        return;
    };
    let run = out.split_off(start);
    let between = |from: usize, to: usize| run.get(from - start..to - start).unwrap_or_default();
    let part = |bounds: &[usize]| match *bounds {
        [from, to] => between(from, to),
        _ => "",
    };
    let mut items: Vec<&str> = bounds.chunks(2).map(part).collect();
    items.sort_unstable();
    let joint = bounds.get(1..3).map_or("", part);
    out.push_str(&items.join(joint));
}

/// The schema as a system of equations, each definition written once: `X where
/// X = {'next?': X}, Y = list[X]`, as [LN26, App. B.2] prints a graph of nodes.
///
/// `where` is no Python, so the form reads back as no schema, and it is as long
/// as the schema where the expression is as long as its unfolding.
///
/// Definitions the text does not tell apart are one equation, so the schema is built
/// again with those merged, in its normal form ([`Schema::identified`]), and read again:
/// two members that name one equation are one member, and what holds it may then be told
/// apart no more. Each reading leaves fewer definitions, and the last merges none, the
/// least system denoting the same trees [AC93, §4.1.4].
fn least(
    py: Python<'_>,
    schema: &Schema,
    pool: &[Py<PyAny>],
    defs: &[Schema],
    mut whole: Whole,
) -> PyResult<String> {
    let (mut schema, mut defs) = (Cow::Borrowed(schema), Cow::Borrowed(defs));
    let mut text = String::new();
    // No reading is asked for past the definitions there are, since each leaves one fewer.
    for _ in 0..=defs.len() {
        let (root, bodies, reached) = &whole;
        let (names, equations) = classes(bodies);
        text = system(root, bodies, &names, &equations);
        // What each definition is: the first of its class, or of the class its equation names.
        let first = |place: usize| {
            let class = named_by(*names.get(place)?, &equations);
            names.iter().position(|name| *name == class)
        };
        let firsts: Vec<Option<usize>> = (0..bodies.len()).map(first).collect();
        if firsts
            .iter()
            .enumerate()
            .all(|(place, first)| *first == Some(place))
        {
            break;
        }
        let mut table = vec![None; defs.len()];
        for (place, first) in firsts.into_iter().enumerate() {
            if let Some(own) = reached.definition(place)
                && let Some(slot) = table.get_mut(own.get())
            {
                *slot = first.and_then(|first| reached.definition(first));
            }
        }
        let read = |tree: &Schema| tree.identified(&table, &defs);
        let root = read(&schema);
        let bodies: Vec<Schema> = defs.iter().map(read).collect();
        whole = printed(py, &root, pool, &bodies)?;
        (schema, defs) = (Cow::Owned(root), Cow::Owned(bodies));
    }
    Ok(text)
}

/// The class of the definitions numbered `name`: another where their equation is its name
/// alone, as a union's is whose members became one.
fn named_by(name: usize, equations: &[String]) -> usize {
    let alone = |equation: &String| {
        let number = equation.strip_prefix(BINDER)?.strip_suffix(BINDER_END)?;
        number.parse().ok()
    };
    iter::successors(Some(name), |name| equations.get(*name).and_then(alone))
        .take(equations.len())
        .last()
        .unwrap_or(name)
}

/// Each tree written with its references by the numbers their definitions have.
fn written(tree: &Printed, bodies: &[Printed], names: &[usize]) -> String {
    let mut text = String::new();
    Writer::new(bodies, Some(names)).write(tree, 0, &mut text);
    text
}

/// The number of each definition's class and the equation of each class, as a finite
/// automaton is minimized [AC93, §4.1.4].
///
/// The numbers are the schema's own and not its table's, which is numbered in the
/// order construction met the definitions: two equal validators number them
/// apart and print alike. All definitions start under one number, and each
/// round numbers them by the text they print under the last one's numbers, in
/// its order, until no round parts two.
fn classes(bodies: &[Printed]) -> (Vec<usize>, Vec<String>) {
    let mut names = vec![0; bodies.len()];
    loop {
        let mut texts: Vec<(usize, String, usize)> = bodies
            .iter()
            .zip(&names)
            .enumerate()
            .map(|(place, (body, name))| (*name, written(body, bodies, &names), place))
            .collect();
        texts.sort_unstable();
        let mut next = names.clone();
        let alike = texts.chunk_by(|a, b| (a.0, &a.1) == (b.0, &b.1));
        for (number, definitions) in alike.enumerate() {
            for (_, _, place) in definitions {
                if let Some(name) = next.get_mut(*place) {
                    *name = number;
                }
            }
        }
        if next == names {
            texts.dedup_by_key(|(name, _, _)| *name);
            return (names, texts.into_iter().map(|(_, text, _)| text).collect());
        }
        names = next;
    }
}

/// The root and the equations it reaches, in the order the text first mentions them,
/// which is what a name goes by.
fn system(root: &Printed, bodies: &[Printed], names: &[usize], equations: &[String]) -> String {
    let mut parts = vec![written(root, bodies, names)];
    let mut met = FxHashSet::default();
    let mut read = 0;
    while let Some(part) = parts.get(read) {
        let mut found = Vec::new();
        let mut rest = part.as_str();
        while let Some((number, after)) = split_binder(rest, &mut String::new()) {
            if met.insert(number)
                && let Some(equation) = equations.get(number)
            {
                found.push(format!("{} = {equation}", binder_mark(number)));
            }
            rest = after;
        }
        parts.append(&mut found);
        read += 1;
    }
    let equations = parts.split_off(1);
    format!("{} where {}", parts.concat(), equations.join(", "))
}

/// The number of the first binder of `text` and the text after it, the text
/// before it added to `before` with what was escaped in it read back.
fn split_binder<'a>(mut text: &'a str, before: &mut String) -> Option<(usize, &'a str)> {
    while let Some((plain, mark, after)) = split_mark(text) {
        before.push_str(plain);
        if mark == BINDER {
            let (number, after) = after.split_once(BINDER_END)?;
            return Some((number.parse().ok()?, after));
        }
        let mut escaped = after.chars();
        before.extend(escaped.next());
        text = escaped.as_str();
    }
    before.push_str(text);
    None
}

/// A name or a repr a schema's own object gave, each mark in it escaped.
fn outside(text: String) -> String {
    if marked_at(&text).is_none() {
        return text;
    }
    let mut escaped = String::with_capacity(text.len());
    for c in text.chars() {
        if MARKS.contains(&c) {
            escaped.push(ESCAPE);
        }
        escaped.push(c);
    }
    escaped
}

/// [`render`] at a level, `depth`, of the tree being printed, its references
/// marked.
fn render_at(
    py: Python<'_>,
    schema: &Schema,
    pool: &[Py<PyAny>],
    defs: &[Schema],
    reached: &Reached,
    depth: usize,
) -> PyResult<String> {
    reached.deepest.set(reached.deepest.get().max(depth));
    let r = |s: &Schema| render_at(py, s, pool, defs, reached, depth + 1);
    Ok(match schema {
        // The one place the spelling is read: `typing.Any` and `anything` are
        // the same set and the same node, and this gives back what was written.
        Schema::Anything(Spelling::Any) => "Any".to_owned(),
        Schema::Anything(Spelling::Top) => "anything".to_owned(),
        Schema::Nothing => "nothing".to_owned(),
        Schema::NoneType => "None".to_owned(),
        Schema::Bool => "bool".to_owned(),
        Schema::Int => "int".to_owned(),
        Schema::Float => "float".to_owned(),
        Schema::Str => "str".to_owned(),
        Schema::Bytes => "bytes".to_owned(),
        Schema::Literal(i) => format!("Literal[{}]", literal_repr(py, pool, i.get())?),
        Schema::Seq { container, shape } => {
            let list = matches!(container, SeqKind::List);
            match (&shape.prefix[..], shape.tail.as_deref()) {
                // Homogeneous: list[T] / tuple[T, ...].
                ([], Some(t)) if list => format!("list[{}]", r(t)?),
                ([], Some(t)) => format!("tuple[{}, ...]", r(t)?),
                // Fixed positional: [A, B] / tuple[A, B].
                (ps, None) => {
                    let body = ps.iter().map(r).collect::<PyResult<Vec<_>>>()?.join(", ");
                    if list {
                        format!("[{body}]")
                    } else if ps.is_empty() {
                        // The nullary product, whose one member is `()`. Python
                        // spells the empty subscript `tuple[()]`; `tuple[]` is
                        // not an expression at all.
                        "tuple[()]".to_owned()
                    } else {
                        format!("tuple[{body}]")
                    }
                }
                // Fixed prefix then a repeated tail.
                (ps, Some(t)) => {
                    let mut parts: Vec<String> = ps.iter().map(r).collect::<PyResult<_>>()?;
                    parts.push(r(t)?);
                    parts.push("...".to_owned());
                    let body = parts.join(", ");
                    if list {
                        format!("[{body}]")
                    } else {
                        format!("tuple[{body}]")
                    }
                }
            }
        }
        Schema::Coll { container, element } => match container {
            CollKind::Set => format!("set[{}]", r(element)?),
            CollKind::FrozenSet => format!("frozenset[{}]", r(element)?),
        },
        Schema::KeyedMap { fields, defaults } => {
            render_keyed_map(py, fields, defaults, pool, defs, reached, depth)?
        }
        Schema::Union(members) => render_union(members, &r)?,
        Schema::Intersection(members) => {
            render_meet(py, schema, members, pool, defs, reached, depth)?
        }
        Schema::Complement(inner) => format!("complement({})", r(inner)?),
        Schema::Instance(i) => render_instance(py, pool, i.get())?,
        Schema::AttrRecord { fields } => {
            render_attr_record(py, fields, pool, defs, reached, depth)?
        }
        Schema::Refine { base, constraints } => {
            let mut markers = constraints
                .iter()
                .map(|constraint| {
                    Ok((
                        discriminant(constraint),
                        render_constraint(py, constraint, pool)?,
                    ))
                })
                .collect::<PyResult<Vec<_>>>()?;
            in_reading_order(&mut markers);
            // A display is no type, and Python 3.11's `typing` refuses one as
            // `Annotated`'s base (`'dict' object has no attribute
            // '__module__'`), which 3.12 takes. Printed as the validator it
            // builds, it reads back on every interpreter, as the same schema.
            let base = r(base)?;
            let base = if base.starts_with('{') || base.starts_with('[') {
                format!("Validator({base})")
            } else {
                base
            };
            let mut parts = vec![base];
            parts.extend(markers.into_iter().map(|(_, text)| text));
            format!("Annotated[{}]", parts.join(", "))
        }
        Schema::Ref(id) => reached.mark(*id, depth),
        // The transient marker `recursive` uses while its own body is being
        // built. A compiled validator holds no such node, so nothing a caller
        // can print reaches this; there is no definition to name yet.
        Schema::SelfRef(_) => GAVE_UP.to_owned(),
    })
}

/// The name a recursive definition is bound to, by how many the text has named
/// before it.
///
/// Single letters while they last, because one definition is the ordinary case
/// and `X` reads as a type variable does. Past them the letter carries the depth,
/// which keeps two nested definitions apart -- a name reused inside its own
/// scope would render a schema that rebuilds a different one.
fn binder(open: usize) -> String {
    match open {
        0 => "X".to_owned(),
        1 => "Y".to_owned(),
        2 => "Z".to_owned(),
        n => format!("T{n}"),
    }
}

/// The finished render, each binder mark replaced by a name it prints nowhere
/// else.
///
/// A binder is a name in the scope of everything its body prints, so one equal
/// to a name the body prints captures it: a class named `X` in the body of a
/// `lambda X:` reads back as the back edge, and the render rebuilds another
/// set. Every name a render prints comes from a class's name or a constant's
/// repr, which are known only once printed, so the binders are named last, each
/// the first of its level's names that no word of the render spells. A word is
/// a run of characters no ASCII punctuation or space breaks, read after the
/// interpreter's NFKC normalization, which reads `Ｘ` as `X`. That is wider
/// than Python's identifiers -- a word inside a quoted string is one too -- and
/// the cost of the width is a suffixed name where a plain one would have read
/// back as well.
///
/// The binders are lettered in the order the text meets them, which in an
/// expression is the order they nest in: one opens inside the last. The names
/// of two never meet: a binder's names are its own letter, alone or with a
/// numbered suffix after an underscore, and no letter has an underscore, so two
/// stay apart as [`binder`] keeps them.
///
/// A mark's character in a printed name or repr was escaped where it was read
/// ([`outside`]) and is written back as it stood, a control character no Python
/// reads outside a string.
fn name_binders(py: Python<'_>, text: String) -> PyResult<String> {
    if marked_at(&text).is_none() {
        return Ok(text);
    }
    let normalized;
    let read = if text.is_ascii() {
        text.as_str()
    } else {
        normalized = py
            .import(intern!(py, "unicodedata"))?
            .call_method1(intern!(py, "normalize"), (intern!(py, "NFKC"), &text))?
            .extract::<String>()?;
        normalized.as_str()
    };
    let taken: FxHashSet<&str> = read
        .split(|c: char| c.is_ascii() && !c.is_ascii_alphanumeric() && c != '_')
        .collect();
    let mut names: Vec<(usize, String)> = Vec::new();
    let mut written = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some((number, after)) = split_binder(rest, &mut written) {
        if let Some((_, name)) = names.iter().find(|(met, _)| *met == number) {
            written.push_str(name);
        } else {
            let name = unprinted(binder(names.len()), &taken);
            written.push_str(&name);
            names.push((number, name));
        }
        rest = after;
    }
    Ok(written)
}

/// `name`, or the first of its numbered spellings no word of the render takes.
///
/// One more spelling than there are words is always enough, and the bound keeps
/// the search finite whatever it is asked.
fn unprinted(name: String, taken: &FxHashSet<&str>) -> String {
    (0..=taken.len())
        .map(|n| {
            if n == 0 {
                name.clone()
            } else {
                format!("{name}_{n}")
            }
        })
        .find(|spelling| !taken.contains(spelling.as_str()))
        .unwrap_or(name)
}

/// Put each run of one kind of item in the order its renderings sort in.
///
/// Construction sorts a set the IR holds as a list -- a union's or a meet's
/// members, a refinement's constraints, a map's clauses -- with the node's own
/// `Ord`, which compares the variant first and then the payload. A payload that
/// names a constant or a class names it by its **pool slot**, which is the
/// order the constants were first seen, not a property of the schema. So
/// `Literal[1, 2]` and `Literal[2, 1]`, `A | B` and `B | A`, and `Annotated[int,
/// Ge(3), Ge(5)]` and `Annotated[int, Ge(5), Ge(3)]` are each one schema by `==`
/// and by `hash`, and printed in the slot order they would be two.
/// `docs/guides/algebra.md` says "`repr` shows it and `==` compares it", so each
/// pair has to be one rendering.
///
/// The variant order is the slot-free part of the sort, so the runs keep it --
/// `int | str` prints in the order every scalar union prints in -- and within a
/// run the rendering is the key, because it is what the reader sees: two items
/// that print the same print the same wherever they sit. A set's order is not
/// part of what it names, so any order reads back as the same schema.
///
/// A run holding a reference is marked instead, and ordered by [`order_run`]
/// once what stands for the reference is written.
fn in_reading_order<K: PartialEq>(rendered: &mut [(K, String)]) {
    for run in rendered.chunk_by_mut(|a, b| a.0 == b.0) {
        if run.len() == 1 {
            continue;
        }
        if !run.iter().any(|(_, text)| refers(text)) {
            run.sort_by(|a, b| a.1.cmp(&b.1));
            continue;
        }
        for (_, text) in &mut *run {
            *text = format!("{ITEM}{text}{ITEM}");
        }
        if let [first, ..] = run {
            first.1.insert(0, RUN);
        }
        if let [.., last] = run {
            last.1.push(RUN_END);
        }
    }
}

/// Render a union's members, each run of one kind in the order
/// [`in_reading_order`] gives it.
///
/// A member printed as a display -- a record `{...}` or a fixed list `[...]` --
/// is not a type, and `|` between it and the next member is Python's own
/// operator on the two values: `{'a': int} | {'b': str}` is a dict merge, read
/// back quietly as the record `{'a': int, 'b': str}`, and a list beside
/// anything is a `TypeError`. Such a union is printed as the `union(...)` call,
/// which reads every display back as the schema it spells.
fn render_union(
    members: &[Schema],
    render: &impl Fn(&Schema) -> PyResult<String>,
) -> PyResult<String> {
    let mut rendered = rendered_members(members, render)?;
    let displayed = rendered
        .iter()
        .any(|(_, text)| text.starts_with('{') || text.starts_with('['));
    in_reading_order(&mut rendered);
    let texts = rendered
        .into_iter()
        .map(|(_, text)| text)
        .collect::<Vec<_>>();
    Ok(if displayed {
        format!("union({})", texts.join(", "))
    } else {
        texts.join(" | ")
    })
}

/// Each member beside its variant, the key [`in_reading_order`] groups by.
fn rendered_members<'a>(
    members: impl IntoIterator<Item = &'a Schema>,
    render: &impl Fn(&Schema) -> PyResult<String>,
) -> PyResult<Vec<(Discriminant<Schema>, String)>> {
    members
        .into_iter()
        .map(|member| Ok((discriminant(member), render(member)?)))
        .collect()
}

/// Render a meet, reading a class's `isinstance` atom beside its declaration
/// back as the class name the user wrote.
///
/// The pair is [`Schema::object_class`], and the name stands for it only where
/// the name builds it ([`names_the_pair`]); the members that are not the pair
/// render as themselves, so a meet that flattened others in beside a class still
/// names the class. Without this the annotation `Pt` would print as
/// `intersection(Pt, object(x=int))` -- the algebra's spelling of a thing the
/// user spelled with one name.
fn render_meet(
    py: Python<'_>,
    schema: &Schema,
    members: &[Schema],
    pool: &[Py<PyAny>],
    defs: &[Schema],
    reached: &Reached,
    depth: usize,
) -> PyResult<String> {
    let r = |s: &Schema| render_at(py, s, pool, defs, reached, depth + 1);
    let named = match schema.object_class() {
        Some((class, declaration)) if names_the_pair(py, class, declaration, pool, defs)? => {
            Some(class)
        }
        _ => None,
    };
    let Some(class) = named else {
        let mut kids = rendered_members(members, &r)?;
        in_reading_order(&mut kids);
        let kids: Vec<String> = kids.into_iter().map(|(_, text)| text).collect();
        return Ok(format!("intersection({})", kids.join(", ")));
    };
    let name = pool_class_name(py, pool, class.get())?;
    // The atom, and the deep check of what the class declares: both are what
    // the name already says. The declaration is named where the fields have
    // names and positional where they do not, and `object_class` answers only
    // where there is exactly one of the two -- so dropping both kinds drops
    // exactly the member it read the class out of. Keeping the positional one
    // printed a `NamedTuple` as `intersection(Point, tuple[int, str])` beside a
    // dataclass printing as `DC`.
    let mut rest = rendered_members(
        members.iter().filter(|member| {
            !matches!(
                member,
                Schema::Instance(_) | Schema::AttrRecord { .. } | Schema::Seq { .. }
            )
        }),
        &r,
    )?;
    in_reading_order(&mut rest);
    Ok(if rest.is_empty() {
        name
    } else {
        let mut parts = vec![name];
        parts.extend(rest.into_iter().map(|(_, text)| text));
        format!("intersection({})", parts.join(", "))
    })
}

/// Whether the class's name builds the class met with `declaration`, which is
/// what printing the name alone in the pair's place says.
///
/// The schema does not record which class declared a member, and a class met
/// with `list[int]` or with a protocol's record has the shape the frontend
/// builds for a class, as has `instance_of(C)` met with a record `C` does not
/// declare. Printed as the name, each read back as a larger set. So the class
/// is asked: first for the kind of member it declares, which answers those
/// meets without building anything, and then for the build of its name,
/// compared with the pair as `==` compares two validators. A build that raises
/// names no pair, and the meet prints whole.
///
/// The build is what checking the name costs: a repr that names a class takes
/// as long as `Validator` of that class does. A repr is a rendering for a
/// person, and a name that reads back as a larger set is wrong at any speed.
fn names_the_pair(
    py: Python<'_>,
    class: ClassIx,
    declaration: &Schema,
    pool: &[Py<PyAny>],
    defs: &[Schema],
) -> PyResult<bool> {
    let Some(Ok(ty)) = pool.get(class.get()).map(|c| c.bind(py).cast::<PyType>()) else {
        return Ok(false);
    };
    if !declares_of_kind(ty, declaration)? {
        return Ok(false);
    }
    let (mut lits, mut built_defs) = (Pool::default(), Vec::new());
    let built = build_root(ty.as_any(), &mut lits, &mut built_defs).map(Some);
    let Some(built) = unless_fatal(built, py, None)? else {
        return Ok(false);
    };
    subtrees_equal(
        py,
        &Schema::meet([Schema::Instance(class), declaration.clone()]),
        &Side {
            definitions: defs,
            pool,
        },
        &built,
        &Side {
            definitions: &built_defs,
            pool: lits.items(),
        },
    )
}

/// Render an attribute record on its own: `object(x=int)`.
///
/// A `Protocol` is the record with no class beside it, and a meet of two
/// classes with attributes holds records the render does not pair with their
/// classes. The form is readable rather than re-parsable, like the `{...}`
/// open-record marker.
fn render_attr_record(
    py: Python<'_>,
    fields: &[Attribute],
    pool: &[Py<PyAny>],
    defs: &[Schema],
    reached: &Reached,
    depth: usize,
) -> PyResult<String> {
    let entries: Vec<String> = fields
        .iter()
        .map(|field| {
            let schema = render_at(py, &field.schema, pool, defs, reached, depth + 1)?;
            Ok(format!("{}={schema}", outside(field.name.to_string())))
        })
        .collect::<PyResult<_>>()?;
    Ok(format!("object({})", entries.join(", ")))
}

fn render_keyed_map(
    py: Python<'_>,
    fields: &[Field],
    defaults: &[MapClause],
    pool: &[Py<PyAny>],
    defs: &[Schema],
    reached: &Reached,
    depth: usize,
) -> PyResult<String> {
    let r = |s: &Schema| render_at(py, s, pool, defs, reached, depth + 1);
    // A pure mapping — no named fields, one clause — is dict[K, V].
    if fields.is_empty()
        && let [clause] = defaults
    {
        return Ok(format!("dict[{}, {}]", r(&clause.key)?, r(&clause.value)?));
    }
    // Otherwise a record/struct: named fields, then any catch-all clauses. A
    // name is spelled by Python's own `repr`, as a pattern is: written between
    // two quotes as it stands, a name carrying a quote would close the string
    // early, and `a': str, 'zz` would print as two fields.
    let mut entries: Vec<String> = fields
        .iter()
        .map(|field| {
            let name = if field.required && field.name.ends_with('?') {
                // A dict display reads every trailing `?` as optional, so no
                // display requires this key, and printed as one it would read
                // back as the record whose key lacks the `?` and is optional.
                // It prints marked instead, a syntax error where it is read, as
                // a constant whose `repr` would read back as another value does.
                format!("<required: {}>", python_repr(py, &field.name)?)
            } else {
                let suffix = if field.required { "" } else { "?" };
                python_repr(py, &format!("{}{suffix}", field.name))?
            };
            Ok(format!("{name}: {}", r(&field.schema)?))
        })
        .collect::<PyResult<_>>()?;
    // Every clause renders as the key-to-value entry it is, the catch-all
    // included. `{'a': int, ...}` read better and rebuilt a *different* schema:
    // `...` is a dict key like any other, so the frontend reads it back as
    // `Literal[Ellipsis]` and the record is closed with an odd field rather
    // than open. The clauses are a set, ordered by a key that reads a literal
    // key's pool slot, so they print in reading order.
    let mut clauses = defaults
        .iter()
        .map(|clause| {
            Ok((
                discriminant(&clause.key),
                format!("{}: {}", r(&clause.key)?, r(&clause.value)?),
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    in_reading_order(&mut clauses);
    entries.extend(clauses.into_iter().map(|(_, text)| text));
    Ok(format!("{{{}}}", entries.join(", ")))
}

fn render_constraint(
    py: Python<'_>,
    constraint: &Constraint,
    pool: &[Py<PyAny>],
) -> PyResult<String> {
    Ok(match constraint {
        Constraint::Ge(i) => format!("Ge({})", operand_repr(py, pool, i.get())?),
        Constraint::Gt(i) => format!("Gt({})", operand_repr(py, pool, i.get())?),
        Constraint::Le(i) => format!("Le({})", operand_repr(py, pool, i.get())?),
        Constraint::Lt(i) => format!("Lt({})", operand_repr(py, pool, i.get())?),
        Constraint::MinLen(n) => format!("MinLen({n})"),
        Constraint::MaxLen(n) => format!("MaxLen({n})"),
        Constraint::MultipleOf(i) => format!("MultipleOf({})", operand_repr(py, pool, i.get())?),
        Constraint::Predicate(i) => match predicate_name(py, pool, i.get())? {
            Some(name) => format!("Predicate({})", outside(name)),
            None => "Predicate(...)".to_owned(),
        },
        Constraint::Regex(pattern) => format!("Regex({})", python_repr(py, pattern)?),
    })
}

/// The name a predicate prints by where that name reads back as the callable: its
/// `__qualname__`, where every dotted part is an identifier, as a class prints by
/// its name. A session holding the name rebuilds the predicate from it. A lambda,
/// a function defined inside another (`<locals>`), a `functools.partial`, an
/// instance with `__call__` and a callable whose `__qualname__` was set to other
/// text have no such name and print as `Predicate(...)`, and so does one whose name
/// raises an ordinary error when read; a fatal signal propagates.
fn predicate_name(py: Python<'_>, pool: &[Py<PyAny>], index: usize) -> PyResult<Option<String>> {
    let Some(predicate) = pool.get(index) else {
        return Ok(None);
    };
    unless_fatal(read_predicate_name(predicate.bind(py)), py, None)
}

/// [`predicate_name`] read off the callable, every error the read raises returned.
fn read_predicate_name(predicate: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    let py = predicate.py();
    let Some(name) = predicate.getattr_opt(intern!(py, "__qualname__"))? else {
        return Ok(None);
    };
    let Ok(name) = name.cast::<PyString>() else {
        return Ok(None);
    };
    for part in name
        .call_method1(intern!(py, "split"), (".",))?
        .try_iter()?
    {
        if !part?
            .call_method0(intern!(py, "isidentifier"))?
            .is_truthy()?
        {
            return Ok(None);
        }
    }
    Ok(Some(stored(name)))
}

/// A string spelled the way Python spells it.
///
/// Rust's `{:?}` is Rust's escaping: it writes `\u{7}` for a control character,
/// which is a truncated escape to Python, and double quotes where Python's own
/// repr picks single. A rendered schema claims to read back, and the marker it
/// renders has a repr of its own, so the pattern inside it is spelled by the
/// interpreter that will read it rather than by the language that printed it.
///
/// A `str`'s `__repr__` raises only `MemoryError`, where the interpreter could
/// not give the text room, and that propagates as every fatal signal does: a
/// render in another spelling would be a schema the rendered one is not.
fn python_repr(py: Python<'_>, text: &str) -> PyResult<String> {
    Ok(stored(&PyString::new(py, text).repr()?))
}

/// A pooled constant, spelled by its own `repr` in full.
///
/// Whole, because a cut constant does not read back: an error message keeps
/// eighty characters of a value, and a render that kept them printed
/// `Literal[10**100]` as a syntax error. A render is as long as its schema, a
/// pattern and a field name already print whole, and a constant is part of the
/// schema as they are. A `repr` raising an ordinary exception -- an `int` past
/// the interpreter's digit limit -- prints [`UNREPRESENTABLE`], a syntax error
/// where it is read; a fatal signal propagates.
///
/// Bounds-checked rather than indexed: a corrupt pool index degrades to a
/// placeholder in the rendered string instead of panicking across the FFI
/// boundary, matching the defensive `.get` posture in the walk. The index is
/// pool-valid by construction, so the miss is an invariant break -- loud in
/// debug, a recognizable placeholder in release.
fn pool_repr(py: Python<'_>, pool: &[Py<PyAny>], index: usize) -> PyResult<String> {
    if let Some(constant) = pool.get(index) {
        let text = constant.bind(py).repr().map(|text| outside(stored(&text)));
        unless_fatal(text, py, UNREPRESENTABLE.to_owned())
    } else {
        debug_assert!(false, "pool index {index} out of range");
        Ok("<unknown>".to_owned())
    }
}

/// A literal's constant, marked where its `repr` reads back as another value.
///
/// A literal admits the values of its constant's own type, so a literal of
/// `S("a")`, `S` a subclass of `str`, refuses the `str` `"a"`. A subclass that
/// writes no `repr` of its own prints `'a'`, which reads back as the `str`: the
/// render would rebuild a schema admitting what this one refuses. So a
/// constant of a subclass of a builtin whose values are written as literals --
/// `int`, `float`, `complex`, `str`, `bytes` -- whose `repr` is the builtin's
/// spelling of it prints as `<S: 'a'>`, a syntax error where it is read, which
/// says what it holds and refuses to stand for anything else. A subclass whose
/// `repr` spells it some other way is printed by that `repr`, as every other
/// constant is: an enum member's `<Level.LOW: 1>`, and a `Shown(1)` that reads
/// back as itself. A bound is marked only where its operand's order is its
/// own ([`operand_repr`]).
fn literal_repr(py: Python<'_>, pool: &[Py<PyAny>], index: usize) -> PyResult<String> {
    let text = pool_repr(py, pool, index)?;
    let Some(constant) = pool.get(index).map(|constant| constant.bind(py)) else {
        return Ok(text);
    };
    let Some(builtin) = derived_builtin(constant) else {
        return Ok(text);
    };
    // The builtin's own `repr` of the value, which runs no user code; one that
    // raises, `int`'s past the digit limit, spells nothing the text can equal.
    let spelled = builtin
        .call_method1(intern!(py, "__repr__"), (constant,))
        .map(|spelled| spelled.str().map(|spelled| stored(&spelled)).ok());
    if unless_fatal(spelled, py, None)?.as_deref() != Some(text.as_str()) {
        return Ok(text);
    }
    let kind = outside(class_label(constant.get_type().as_any())?);
    Ok(format!("<{kind}: {text}>"))
}

/// A bound's or a step's operand, marked where it reads back as another one.
///
/// The walk asks `x >= b` and `x % b`, and Python reads a builtin subclass's
/// operand through the subclass's reflected method where it writes one, ahead of
/// the builtin's: `RevInt(5)`, whose order is reversed, puts `0` in
/// `Ge(RevInt(5))` and out of `Ge(5)`. Where its `repr` is the builtin's
/// spelling, the render would read back as the builtin's bound, another set, so
/// it is marked as a literal of the same constant is, `<RevInt: 5>`. A subclass
/// keeping the builtin's order and remainder reads back as the same set and
/// prints as its `repr`; one whose methods cannot be read is marked.
fn operand_repr(py: Python<'_>, pool: &[Py<PyAny>], index: usize) -> PyResult<String> {
    let Some(operand) = pool.get(index).map(|operand| operand.bind(py)) else {
        return pool_repr(py, pool, index);
    };
    let Some(builtin) = derived_builtin(operand) else {
        return pool_repr(py, pool, index);
    };
    let read = [
        intern!(py, "__lt__"),
        intern!(py, "__le__"),
        intern!(py, "__gt__"),
        intern!(py, "__ge__"),
        intern!(py, "__mod__"),
        intern!(py, "__rmod__"),
    ];
    if unless_fatal(keeps(&operand.get_type(), &builtin, &read), py, false)? {
        pool_repr(py, pool, index)
    } else {
        literal_repr(py, pool, index)
    }
}

/// The builtin with a literal spelling `constant`'s type strictly derives from.
///
/// `bool` is such a builtin itself, though it derives from `int`: `True`
/// reads back as the `bool`, and no class derives from `bool`. Read through
/// `int`, it would be marked wherever `int`'s `repr` spells it `True`, as it
/// does on `PyPy`.
fn derived_builtin<'py>(constant: &Bound<'py, PyAny>) -> Option<Bound<'py, PyType>> {
    let py = constant.py();
    if constant.is_exact_instance_of::<PyBool>() {
        None
    } else if derives_from::<PyInt>(constant) {
        Some(PyInt::type_object(py))
    } else if derives_from::<PyFloat>(constant) {
        Some(PyFloat::type_object(py))
    } else if derives_from::<PyComplex>(constant) {
        Some(PyComplex::type_object(py))
    } else if derives_from::<PyString>(constant) {
        Some(PyString::type_object(py))
    } else if derives_from::<PyBytes>(constant) {
        Some(PyBytes::type_object(py))
    } else {
        None
    }
}

/// Whether `constant` is an instance of a strict subclass of `T`.
fn derives_from<T: PyTypeCheck + PyTypeInfo>(constant: &Bound<'_, PyAny>) -> bool {
    constant.is_instance_of::<T>() && !constant.is_exact_instance_of::<T>()
}

/// Render a class atom: the class's name, or `instance_of(Name)` where the name
/// alone would read back as more.
///
/// The name of a dataclass or a named tuple builds the class met with the
/// fields it declares, so the atom on its own prints as the call that builds
/// it. The class is asked, rather than the node: an atom carries no record of
/// how it was spelled.
fn render_instance(py: Python<'_>, pool: &[Py<PyAny>], index: usize) -> PyResult<String> {
    let name = pool_class_name(py, pool, index)?;
    let declares = match pool.get(index).map(|class| class.bind(py).cast::<PyType>()) {
        Some(Ok(class)) => declares_fields(class)?,
        _ => false,
    };
    Ok(if declares {
        format!("instance_of({name})")
    } else {
        name
    })
}

fn pool_class_name(py: Python<'_>, pool: &[Py<PyAny>], index: usize) -> PyResult<String> {
    if let Some(class) = pool.get(index) {
        Ok(outside(class_label(class.bind(py))?))
    } else {
        debug_assert!(false, "pool index {index} out of range");
        Ok("<unknown>".to_owned())
    }
}
