# The schema frontend

`crates/valgebra-py/src/build.rs` turns a Python schema description into the IR.
It is the only place a Python object becomes a pooled index, and the only place
that decides what an annotation means.

The file is the dispatch, the pool and the guard; each section below that names
a *surface* is a module beside it:

| module | the section it follows |
|---|---|
| `build/refine.rs` | How `Annotated` metadata is read |
| `build/classes.rs` | What a class declares |
| `build/generics.rs` | What a parametrized form says |
| `build/dialect.rs` | Three rejections that belong at compile time (the regex dialect) |

## How `Annotated` metadata is read

`parse_constraint` reads a constraint off **the `annotated_types` vocabulary**
and off nothing else that carries the same names. A marker whose class derives
from a class of that module contributes the `ge`, `gt`, `le`, `lt`,
`min_length`, `max_length` or `multiple_of` it carries, and a subclass of `Ge`
is read as a `Ge`; `Probe` in `build/refine.rs` owns the names. A `pattern`,
with its `flags`, is read off valgebra's `Regex` and a compiled `re.Pattern`
and nothing else. The frontend never imports `annotated_types`:
`derives_from_vocabulary` compares each class in the marker's method
resolution order by `__module__`, and `is_pattern_marker` finds its two classes
in `sys.modules`.

**An attribute name is no protocol.** msgspec's `Meta`, pydantic's `Field` and
`AfterValidator`, and a class of a caller's own may each carry a `ge`, a
`pattern` or a `func` and mean what their own library means by it. Read by
name, `Meta(pattern="a+", max_length=3)` would be a whole-string pattern with
its length dropped, where msgspec searches and keeps the length; `Meta(ge=0)`
would be refused for the pattern it leaves unset; and `AfterValidator(f)` would
be called as a predicate and judge a value by the truth of what `f` returns.
Each is that
library's metadata, and is ignored, as pydantic ignores msgspec's and msgspec
pydantic's. The vocabulary's README says how a third party joins it -- a
`GroupedMetadata` that yields the vocabulary's markers -- and that is read:
pydantic's `StringConstraints` is one. A proposal to read another library's
names starts from the test it fails, `test_another_librarys_marker_is_ignored`
in `tests/test_pydantic_boundary.py`.

**A class is never read as a marker**, and is settled before any attribute of
it is read as a value. A marker *class* exposes descriptors where an instance
exposes values: `at.Ge(0)` carries `ge = 0`, while `at.Ge` carries the slot
descriptor that reads it, and taking that for a bound builds a comparison no
value is ordered against. Calling one is the same trap a step later —
`Kilograms(1.5)` constructs a unit marker rather than answering whether `1.5`
belongs.

A class whose instances would be read or refused — a class of the vocabulary
other than the two that exclude no value, or a pattern marker's class — is a
marker written without its parentheses, and is **refused** with the
spelling that was meant: ignored, it would widen the schema to its base in
silence. Any other class is metadata this frontend does not recognize, and is
ignored.

**A typing form is never read as a predicate**, though every one is callable:
`is_typing_form` in `build/refine.rs` knows one by its class:
`types.GenericAlias` by identity, since PyPy defines it in a module of its own,
and any other by its module, `typing` or `typing_extensions`, which no
predicate's class names. Called with a value, `list[int]` builds a list and
`at.IsFinite[float]` a float, so read as a predicate the truth of what comes
back would be the verdict: `Annotated[float, at.IsFinite[float]]` would admit
infinity and refuse zero. The rule mirrors the
one for a class: an `Annotated` alias carrying something this frontend would
read where the alias stands is refused, and any other typing form is ignored.
A PEP 695 alias is read through to the form its value names first
(`aliased_form`), plain, chained or applied to arguments, so `type Pos =
Annotated[int, Gt(0)]` in metadata is refused as the alias it names is; it has
no `__metadata__` of its own, so read as itself it would be ignored. Aliases
naming each other in a
cycle name no form and are ignored. `typing`'s alias is not callable, so it
reaches this reading from the arm after the predicate's.

PEP 702's `deprecated` is read with them. `typing_extensions` re-exports the
standard library's from 3.13, whose class `warnings` defines -- `_py_warnings`
from 3.14, where the pure-Python implementation lives -- so the two modules are
in the list: `deprecated` is the one callable class either defines. Its call
raises for a value that is neither a class nor a function, so read as a
predicate, `Annotated[int, deprecated("...")]` would refuse every value from
3.13 and be `int` below it, where the class is `typing_extensions`' own.

**A decorator function is a predicate.** What the rule recognizes is an
*object* whose class is a typing form's or `deprecated`'s. A decorator is a
`builtins.function`, as a predicate is, and its module says nothing about what
it does: `typing.final` and `math.isfinite` are both the standard library's.
So `dataclasses.dataclass`, `abc.abstractmethod` and `typing.no_type_check` in
metadata are called and refuse every value, and `typing.final` and
`typing.override` refuse `0`. The refinements page states the limit.

**A predicate answers when it is called.** A refinement is well formed where its
predicate is a proposition [JV20, Fig. 3.3], and a function written `async def` or
holding a `yield` is none: its call returns before its body runs, and what it
returns is true of every value. So it is refused where it is written, as a marker
class without its parentheses is, since each would widen the schema to its base in
silence. `answers_when_called` in `build/refine.rs` reads the flags of the code a
call runs first, through a `functools.partial`, `Not`, a method and the `__call__`
of a class. It does not follow `__wrapped__`: `functools.wraps` puts an `async def`
under a function that waits for it, which answers. A callable that hands such a
computation back some other way is told by what it returns
([the walk page](walk.md)).

**A compiled validator narrows by its set**, and is read before any attribute:
`build_refine` meets the refined base with every validator the metadata holds,
grouped or not, so `Annotated[T, v]` is `intersection(T, v)`. It is this
library's own statement of a set, written to narrow the base; ignored as
unrecognized metadata, it would widen the schema to `T` in silence.

The rest are read in this order:

1. a marker carrying a true `__is_annotated_types_grouped_metadata__`, on its
   type or on itself — each marker it yields is read in turn, to `MAX_GROUPING_DEPTH` levels of
   grouping, and nothing is read off the group itself. What a group carries as
   attributes is its members' to say: `StringConstraints` carries a `pattern`
   and yields it as an object of pydantic's own, which pydantic searches with,
   and read off the group it would be a whole-string match;
2. a pattern marker — its `pattern`, with its `flags`;
3. a marker of the vocabulary — the bounds, lengths and step it carries;
4. a marker that is itself callable — the marker becomes the predicate;
5. otherwise, a marker of the vocabulary carrying a callable `func` — its
   `.func` becomes the predicate, which is `Predicate`;
6. otherwise, a marker that contributed nothing above and whose class is itself
   one of the vocabulary's — refused, since it was written to narrow this
   schema and ignoring it would admit what it excludes. The documentation
   marker and `Unit` exclude no value, so `narrows_nothing` exempts them by
   name and each is ignored: one documents an annotation, and the other names
   what a number is measured in and leaves the reading to the consumer. The
   first is named `DocInfo` before annotated-types 0.8.0 and `Doc` from it,
   where `doc()` makes a class of its own for want of `typing_extensions`'.
   A class *deriving* from
   the vocabulary is read for the vocabulary's names and otherwise ignored, as
   the README asks of metadata a consumer does not recognize: pydantic derives
   the object carrying `StringConstraints`' pattern from `BaseMetadata`.

Metadata matching none of these is ignored, which the typing spec says a
consumer should do with metadata it has no logic for.

**Reading a constant, a mapping, a class or a sequence in the metadata as a
schema is refused.** The spec leaves the reading to the consumer -- "deciding
how to interpret the metadata (if at all) is the responsibility of the tool or
library" -- so the refusal is this frontend's rule, not the spec's: what it
reads there is its own statement of a set, a compiled validator, and the
vocabulary other libraries share. Each of the four is a form other libraries
write for their own reading -- a description, a mapping of options, a unit
class, a list of tags -- and read as a schema, `Annotated[int, "user id"]`
would be `int` met with the literal `"user id"`, a set with no member, and no
library would say so. The set a schema author means is spelled
`Annotated[T, Validator(s)]` or `intersection(T, s)`. A proposal starts from
the test it fails: `test_metadata_another_library_writes_is_ignored` in
`tests/test_refinements.py`, which holds each of the four kinds to the base it
annotates.

**A question the frontend asks of user code carries a fatal signal out.** A
marker's attributes, a bound's conversion to a float, a length bound's
`__index__`, a step's comparison with zero, the class a bound says it is, a
class's protocol and unpacking flags, and the repr a refusal names each read an
ordinary exception as a documented fallback -- a marker from somewhere else, a
bound that is not a float or not a length, a flag that is not set, an object
that is `<unrepresentable>`. `errors::unless_fatal` is that reading, and it
raises a fatal signal rather than reading it: read as a fallback, an
interrupted `isinstance(bound, Number)` is a bound with no order, and the build
refuses the marker with a sentence about the wrong cause.

**A constraint that can be asked of no kind of the base is refused where it is
written.** A refinement is well formed where its predicate is well sorted over
its base [JV20, Fig. 3.3], and an `int` has no length of its own: `len(5)`
raises, the walk reads a raise as a non-member, and `Annotated[int, MinLen(1)]`
would leave every `int` out and say nothing about why. A class deriving from
`int` may write a `__len__`, and `Annotated[Flags, MinLen(1)]` over that class
builds. The rule that says which bases a constraint can be asked of is the
core's `carries` module, with three answers: every value, no kind the base is
written over, or the base does not say. Only the second is a refusal. A union answers for its members, so `Annotated[int | str,
MinLen(1)]` is the non-empty strings; an intersection, a complement and a
reference do not say; and an order bound is asked about the pair, since
Python orders a value only within its own group. The laws' buildable fragment
draws its refinements through the same module, so the pairs the generator
draws are the pairs the frontend builds by construction rather than by two
tables kept alike.

**A name is a handle, and an absence is not an exception.** Every attribute a
marker is asked for is asked by an interned `PyString` the interpreter already
holds, because text would be decoded into a fresh string and hashed before the
lookup could begin, once per name per marker. The rule is the whole frontend's
and not the marker reading's: the dispatch asks `__metadata__`, `__origin__`
and `__supertype__` the same way, a class node asks `_is_protocol` and a
protocol `__protocol_attrs__` the same way, and each is asked *optionally* --
`getattr_opt` rather than `hasattr` and then `getattr`, which is one lookup
instead of two and no exception where the answer is no. Below 3.13 `PyO3`
reads that answer as an `AttributeError` raised and cleared, and a class
formats the error's message on the way, so on 3.12 a class is asked through
the builtin `getattr` with a default (`optional_attribute` in
`build/classes.rs`), whose lookup answers a class's miss without building it;
3.11 builds the error on either road. `__args__`, whose
presence is all the dispatch reads, is asked by `hasattr`, one lookup through
`PyObject_HasAttrWithError`. And a marker carries one or two
of the eleven names and not the rest, so absence is the common answer, and giving
it by *raising* costs an exception built, thrown and dropped — four hundred of
them to compile fifty fields. Which names a marker can carry is a property of
its type (`Ge` is a `slots` dataclass, so `Ge.ge` is the descriptor
that reads the slot and `Ge.gt` does not exist), so the type is read once and
its answer kept, and a marker that keeps its values in a dictionary of its own
is read from that dictionary. A type with a `__getattr__` hook, or a
`__getattribute__` other than the generic lookup, answers for names neither
holds, and is asked for everything. The answer is the type's as first read and
is kept for the process, so a class given one of the names or a hook after a
marker of it is read keeps the reading it was first given (`Probes` in
`build/refine.rs` says why no portable reading notices).

**Callability is how `annotated_types` tells its two marker shapes apart**, so
the order is its rule rather than a heuristic. `Not` defines `__call__` because
calling is what applies the negation; `Predicate` deliberately does not, and
carries its callable on `.func`. Both carry a `.func`, so reading that attribute
first would strip `Not` of its negation — and a `functools.partial` of its bound
arguments, since it has one too.

A class is excluded from the first arm although it is callable, because calling
one **constructs** rather than asks. `Kilograms(1.5)` builds a unit marker; it
does not answer whether `1.5` belongs, and a constructor that rejects the value
would leave the schema uninhabited. Every other callable — a function, a lambda,
a bound method, an object with `__call__` — is asked.

No other library in the ecosystem reads a bare callable as a constraint:
pydantic requires `AfterValidator`, beartype `Is[...]`, and `annotated_types`
supplies `Predicate`; msgspec reads no callable constraint at all, since its
`Meta` carries none. The typing spec leaves the choice to the
consumer, so this arm is a deviation rather than a defect — and the class
exclusion is where the deviation stops being ergonomic and starts being a trap.

### What the order buys

Three markers turn on it, and the wrong order is wrong for two:

| marker | callable | `.func` | read as |
|---|---|---|---|
| `annotated_types.Not(f)` | yes | yes | the marker — calling it applies the negation |
| `functools.partial(eq, 1)` | yes | yes | the marker — calling it supplies the bound arguments |
| `annotated_types.Predicate(f)` | no | yes | `.func` — the marker raises if called |

`tests/test_refinements.py` holds one row each, because a marker of a shape the
suite never receives is a defect nothing reports: read by its `.func`, `Not`
inverts every verdict under it, and a suite with no `Not` row passes.

## The dispatch order is load-bearing

`build_schema` tries forms in an order chosen for the common path, not for
symmetry:

1. `None` — before anything, since it is the most common leaf.
2. `typing.Any` — before the type-object branch, because `Any` is itself a
   class and would otherwise be taken for an ordinary type.
3. `Never`/`NoReturn` — the lattice bottom.
4. `Annotated` written bare — refused, since it annotates nothing. Below 3.13 it
   is a class, which the next step would read as an `isinstance` test no value
   passes.
5. **A plain type or class** — a scalar, `object`, a TypedDict, a dataclass, an
   enum, a protocol. Taken before the typing introspection below because a type
   never has a typing origin, so this skips a `get_origin` call per scalar node.
6. **An exact `bool`, `int`, `float`, `str` or `bytes`** — a literal of itself.
7. **An already-compiled validator**, whose pool is interned into this one -- a
   constant by value for an exact builtin scalar, a bound method by its object and
   its function, and any other by identity (`constant_of` in `build.rs`) -- and
   whose definitions are placed in this one's table: a definition the table
   already holds, up to a renaming of the definitions, is that definition
   (`place_definitions` in `build.rs`), and the rest are appended. The first operand
   into a pool that holds nothing brings its constants as they stand, with no key
   read. An operand whose constants keep their slots and whose definitions keep
   their places is the handle it holds (`Placed::Kept`), with no walk of its nodes.
   Both after the type branch, because a record's fields are types and a type is
   answered there for a flag test. Then **an exact `dict` and an exact `list`**, the
   literals step 11 reads, read there by their type alone.
8. **An alias of a builtin container, a union written with `|`, and a
   `Literal[...]`** — read off the object's `__origin__` and `__args__`
   (`builtin_alias` in `build.rs`). Then **a member of an enumeration**, the
   constant it is (`is_enum_member` in `build.rs`). Every step below reads an
   object by what it is an instance of, and a member may be an instance of
   anything: one over a `list` would be the list literal, which holds a value its
   own enumeration refuses.
9. `Annotated[T, ...]` — the refinement metadata.
10. Anything with a typing origin — `typing.List[int]`, an alias of a class of
    the program's.
11. PEP 695 aliases, `NewType`, native list and dict literals. An alias's value
    and a `NewType`'s supertype are type *arguments*, read as a parametrized
    form's are (`build_type_argument` in `build/generics.rs`): a string there
    is a forward reference and refused, where read as a constant
    `NewType("N", "int")` would be the literal `'int'`.
12. Anything else — a literal of itself, except a forward reference, an
    `InitVar`, `TypedDict` or `NamedTuple` itself, a typing construct, a
    callable that is no class, and a marker, each refused by name
    (`build_unrecognized` in `build.rs`).

Moving a branch earlier is a behavior change, not a refactor. `Any` above the
type branch is the sharp one. Steps 6, 7 and 8 are the moves that are not, and
the argument is what makes them safe: an exact builtin scalar's type carries no
`__metadata__` or `__supertype__`, `get_origin` answers `None` for it, and it is
no container and no special form, so every arm before the fallthrough lets it
through; a validator has no subclass and matches no arm before its own. Taken
last, each pays an attribute read, a call into `typing` and a dozen tests first,
which measures at three quarters of compiling a two-thousand-constant `Literal`
and two thirds of a `union` of five hundred validators. An exact `dict` lets
every arm through for the same reasons -- it carries neither name, `get_origin`
answers `None` for it, and it is no alias, no list, tuple, set or frozen set and
no `frozendict` -- so it reaches the dict literal's arm whatever it holds, and
an exact `list` the list literal's; a subclass of either may carry
`__metadata__` and `__origin__`, and takes the arms between, which read it as
the `Annotated` form it claims to be.
`test_an_exact_dict_is_a_record_and_a_subclass_is_asked_what_it_is` in
`tests/test_records.py` holds both readings, of a list too. An exact
`types.GenericAlias` hands `__metadata__` on to its origin, and a builtin
container is a static type no assignment reaches, as `types.UnionType` is, and a
`Literal[...]` hands on no name written between double underscores, so none of
the forms carries that name; `typing.get_origin` and `typing.get_args` have no
other branch for them than the two attributes, and rewrite the arguments only of
an alias of `collections.abc.Callable`, which is no builtin container. An alias
of any other origin may hand `__metadata__` to a class of the program's, and
takes the steps below. Taken after them, step 8 pays an `AttributeError` raised,
formatted and cleared, and three Python calls, which measures at two thirds of
compiling `int | str | list[int] | dict[str, int] | None`.
`a_builtin_alias_reads_as_the_typing_introspection_reads_it` holds the two
readings to one answer.

Wherever the frontend asks an object its typing origin, it asks `origin_of` in
`build.rs`, which calls `typing.get_origin` only where the object's type does not tell
the answer (`origin_by_type`). The function answers `Annotated` for its alias, the
`__origin__` of an instance of `typing`'s other alias classes, of the builtin alias and
of the two halves of a `ParamSpec`, the union for one written with `|`, and `Generic`
for itself. An object is an instance of a class where its type descends from it, or
where the `__class__` it shows does, so an object that shows its own type, which
descends from none of these, has no origin. So a member of an enumeration in a
`Literal`, an argument of a `tuple[...]` and a field of a dict literal are read with no
Python call. The call is made for `Annotated`'s alias, for `Generic`, for an object that
shows another type than its own, and for every object on a release that names one of the
classes otherwise
(`an_origin_read_off_the_type_is_the_one_typing_answers`,
`test_a_common_form_is_read_without_a_call_into_typing`).
`an_exact_builtin_scalar_is_its_own_constant`
holds the first reading to exactly the five types.

**A `typing_extensions` spelling reads as its `typing` one.** Before the release
that adds a form to `typing`, `typing_extensions` defines it with an object of
its own, and an identity check against `typing` alone reads it as something
else: before 3.13 `ReadOnly[int]` as an unsupported form, and before 3.15 a
`TypeAliasType` as a literal of the alias. `Extensions` in
`build.rs` holds those objects, looked up in `sys.modules` once the module has
finished loading -- a module is in `sys.modules` while its body runs, and a
form read then would be kept as absent -- and is asked only where a form would
otherwise be misread, each place naming the `Extensions` field it reads. A
schema naming none of them pays nothing for it.

## What a class declares

Dispatch step 5 takes any plain type, and what it builds depends on what the
class *says about itself* rather than on what it is called. The order is the
order of the questions, and each is asked of an attribute the runtime fills in:

1. **A builtin scalar** — `bool`, `int`, `float`, `str`, `bytes`, `NoneType` —
   is its own node.
2. **A bare container class** is its kind: `list` admits every list, which is
   the set `list[object]` names and the set the typing spec assigns an
   unparameterized generic. Read as an `isinstance` atom it would be a
   different sort of thing from the sequence node beside it, and neither
   spelling would be decided below the other.
3. **`object`** is the lattice top, and a bare `Union`/`Optional` — a class on
   some Pythons — is refused, because it is a form rather than a value. So is
   bare `Generic`, by identity: it is the base a generic class derives from,
   the annotation grammar has no production for it, and read as a class it
   would be the instances of every generic class.
4. **A `TypedDict`** declares itself by carrying `__required_keys__`, and
   becomes a keyed map. A name in a field's annotation is what it means where
   the class that declares the field is written: a type parameter of that class,
   then a name of its module. `get_type_hints` answers so for a class whose
   bases are on its `__mro__`, and a `TypedDict`'s are not: the runtime copies
   its bases' annotations into its own, text and all, and the call reads the
   text in the module of the class it is handed. So `record_hints` finds the
   class that declares each field, down the bases each was written deriving
   from, and has the call evaluate each class's annotations as that class's own
   (`test_an_inherited_field_is_read_in_the_module_that_declares_it` in
   `tests/test_classes.py`). From 3.14 a class's `__annotate__` is closed over
   the annotations its own body writes, which tells a field written again from
   one inherited; below, an inherited annotation is the base's own object.
   3.11's `typing` records no bases for a class none of whose bases is generic,
   and a forward reference that is the whole annotation still names its module:
   a name quoted inside a form, `list["Id"]`, is read there in the module of the
   class compiled. `typing_extensions.TypedDict` records the bases on 3.11 too.
   The type variables the generic bases bind are put in place (`bound_hints`,
   and `Scopes::bind` for a `TypedDict`: the arguments the class is applied to,
   each base's arguments read off the original bases depth first, a default
   where nothing binds one; a class with no `Generic` on its `__mro__` binds
   nothing). A default written as a string is the forward reference PEP 696
   makes it, which the runtime keeps as written, so a field that is the
   parameter alone refuses it as the same string written as the argument is
   (`test_a_default_written_as_a_string_is_refused` in
   `tests/test_generic_classes.py`). Each class keeps a scope of its own, its
   parameters bound to what the class deriving from it gives them, and a field
   is substituted in the scope of the class that declares it -- for a dataclass
   or a named tuple, the first class on the `__mro__` whose own body annotates
   it, the one `get_type_hints` takes the hint from -- so a `TypeVar` a subclass
   reuses for its own parameter is two parameters, as `typing` and mypy read it.
   A generic class written bare names none of them, whatever `TypeVar` objects
   it shares with the class whose field it is: it is itself with its own
   defaults, whole (`substitute` in `build.rs`) as inside a form
   (`test_a_class_written_bare_keeps_its_own_default` in
   `tests/test_generic_classes.py`). So is a base written bare: `class
   Child(Base)` derives from `Base` at its defaults, and a field declared with a
   parameter of `Base` that has none is refused naming `Base[...]`, since PEP 484
   reads it as `Any` (`test_a_base_written_bare_takes_its_defaults`). Below 3.12
   `typing.TypedDict` keeps no record of a base written bare, and such a field is
   refused as the type variable it is. A class two bases reach under two
   arguments is refused. The fields are not the raw `__annotations__` (see the reading
   below): under `from __future__ import annotations` those are strings, so a
   `NotRequired[...]` is invisible to the class's own key sets, which read every
   such key as required. A qualifier on the resolved hint wins over the key
   sets, and a qualifier may wrap another. `qualified_required` reads on below
   the first presence qualifier it meets, through `Annotated`, because a form
   the typing spec calls an error is read where it names one set and refused
   where it names two: `Required` and `NotRequired` on one item name two records
   and are refused, and a qualifier nested in itself, `Required[Required[T]]`,
   names one and is read as the one. The keys it does not name are what PEP
   728's two attributes say, read off the class: `__closed__` shuts them,
   `__extra_items__` types them, and neither leaves the record open over string
   keys. The runtime writes both on every class with that class's own keywords,
   and the spec's open default holds "except when inheriting from another
   TypedDict that is not open", so a class that gives neither reads its bases:
   `inherited_tail` walks `__orig_bases__` depth first and takes the first base
   that states one. "No `extra_items` given" is written with the `NoExtraItems`
   sentinel of the implementation that built the class, the one in its
   metaclass's module -- `typing`'s and `typing_extensions`' are two objects
   before 3.15. An implementation older than the sentinel writes `None` for it;
   with one, `None` is the type the extra values have. `extra_items` is an
   annotation of the class that gives it, as a field is: a string, whole or
   inside a form, is the string annotation the spec reads where a type
   expression goes, which the runtime keeps as written, so `annotation_of`
   evaluates it as that class's own annotations are, and a parameter of the
   class takes its argument there
   (`test_extra_items_is_read_where_its_class_is_written` in
   `tests/test_classes.py`). An inheritance the spec calls an error -- a child
   of a closed base written `closed=False` or with an `extra_items`, a
   `closed=True` child of a base with `extra_items` -- names one set under the
   same rule as a self-nested qualifier, and is read as the child's own keywords
   say, as pydantic reads it; the child is what the caller wrote. A qualifier
   qualifies an item where it is declared and nowhere else (PEP 655, PEP 705):
   given as a class's type argument or a type parameter's default, bare or under
   `Annotated`, it would be substituted into a field and read as that item's
   own, so it is refused there (`no_qualifier_among` and `no_qualifier_as` in
   `build/classes.rs`), and `Required` or `NotRequired` given as `extra_items`,
   which PEP 728 makes an error, is refused too; `ReadOnly` there is read
   through.
5. **An enum** is an instance check against the enumeration class.
6. **A dataclass or a `NamedTuple`** is an instance check *plus* a deep check
   of each declared field, so a value of the right class with a field of the
   wrong type is not a member. Its field types are `bound_hints`, as a
   `TypedDict`'s are, so a field declared `T` through a base applied to `int`
   is an `int`. `instance_of` is this step with the declaration
   left unread (`build_instances` in `build/classes.rs`): the class's atom for
   these two, a `TypeError` for a `TypedDict` or a `Protocol`, whose values are
   not instances of the class, and for every other class the node this step
   builds. A field
   hint `Final[T]` is read as `T` (`field_hint`): the typing spec makes it a
   dataclass field holding a `T`, and `Final` says the name is not rebound.
   `Annotated[Final[T], m]` is read as `Annotated[T, m]`, since `Annotated`
   wraps a qualifier without changing what it says, and
   `Annotated[ClassVar[T], m]` is refused: a class variable to the spec and a
   field to `dataclasses`, which reads only an outermost `ClassVar`. A dataclass's fields are an attribute record; a
   named tuple's are the fixed tuple shape of its positions instead
   (`named_tuple_positions` in `build/classes.rs`), which carries the arity as
   well as the types. A field the hints do not carry — a `collections`
   namedtuple's — takes `anything` at its position, which checks the arity
   without the types. The positions are the `_fields` of the class directly above
   `tuple` on the order, which is what an instance stores: a subclass can write
   `_fields` and adds no position, and `platform.uname_result` names a sixth,
   computed on demand, over five stored items.
7. **A `Protocol`** is the record of the members it declares: an
   `AttrRecord` with one attribute per member and no class beside it, so
   it denotes every value whose attribute, read by `getattr`, holds what the
   member declares. The members are the names `typing` lists --
   `__protocol_attrs__`, which every protocol carries from 3.12 and a
   `typing_extensions` protocol on every release, and otherwise
   `typing._get_protocol_attrs`, the derivation that attribute caches.
   `protocol_members` in `build/classes.rs` classifies each one, and
   `each_protocol_member_is_classified_as_typing_lists_it` holds the
   classification to `typing`'s own caches on the releases that have them:

   | member | where the classifier finds it | its field |
   |---|---|---|
   | data | an annotation names it | the annotation's set |
   | method, special method | the class attribute is callable | the `Callable` atom, as `Callable[...]` reads |
   | property | the first class on the `__mro__` defining it holds a `property` or a `functools.cached_property` | the getter's return annotation, or the cached function's, or `anything` |
   | value | the class attribute is neither callable nor a property | `anything`: present, holding anything |

   `@runtime_checkable` is not read. It is what lets `isinstance` answer, and
   nothing here asks `isinstance`, so one declaration is one set with the
   decorator, without it, and with its mark inherited from a base -- and the
   same set on every release, where `isinstance` finds a member by `hasattr`
   on 3.11 and by `inspect.getattr_static` from 3.12.
   `test_a_protocol_admits_the_same_values_on_every_release` in
   `tests/test_frontend_forms.py` holds the values those two answer apart.

   Three shapes are refused, each in `tests/test_refusal_messages.py`:
   `typing.Protocol` itself, the base a protocol is declared from, which
   declares nothing; a generic `Protocol[T]`, which names one set per type
   argument and has no reading of its parameters yet; and a member declared
   `ClassVar` or `Final`, bare, parametrized or under `Annotated`, whose
   qualifier says where the value lives rather than what it is. A protocol naming itself in a member is refused by the
   depth guard, with `recursive(...)` named, as a dataclass is.
8. **Any other class** names its instances: the remaining builtins, the
   `collections.abc` ABCs, and every user class, uniformly.

**A class's annotations are read as written where evaluating them would change
nothing.** `get_type_hints` evaluates forward references, and on a class with
none it hands back the objects it was given -- after copying every base's
namespace and walking every annotation in Python, which is 60 to 70% of
compiling a dataclass or a `TypedDict`. `annotations_as_written` in
`build/classes.rs` takes the call's own reading step for step: reversed
`__mro__`, each base's own annotations, `None` as `type(None)`. What
`typing._eval_type` would rebuild -- a string, a `ForwardRef`, a builtin alias
with a string argument, an unpacked alias, a `collections.abc.Callable` -- is
evaluated: off one lookup where the text is the name of a class `type` made
(`class_named`), and else by the call, handed what is left of one class's
annotations rather than the class (`evaluated_in`), so a postponed class pays an
evaluation for the forms among its annotations and none for its names. A class
marked `__no_type_check__` is left to the call, and a failure inside the reading
is a decline too, so an error a caller sees is the call's. A base among
`object`, `tuple`, `dict` and the other static builtins `annotates_nothing`
names is not read at all: no assignment reaches such a type and its namespace
holds neither `__annotations__` nor `__annotate__`, so it contributes the empty
table on every release. From 3.14 reading it anyway is a call into
`annotationlib.get_annotations`, where those two names raise an `AttributeError`
with its message formatted for the call to drop -- most of a `NamedTuple`'s
build on 3.14 and 3.15, whose `__mro__` ends in `tuple` and `object`.
`a_builtin_base_holding_no_annotations_is_not_asked_for_them` holds the list to
the reading it skips. Every other base is read from 3.14 as
`annotationlib.get_annotations` reads a class first, through `type`'s own
`__annotations__` descriptor, whose `dict` the call copies and hands back
(`own_annotations`): the call is two Python functions per class, and it answers
only what the descriptor leaves -- `None`, a `dict` subclass, an error -- by
asking the descriptor again. A class whose annotations raise is evaluated once
more that way before the error leaves, and `get_type_hints`, which the decline
runs, evaluates it again regardless. Both readings are compiled for the one
interpreter the extension is built for, `#[cfg(Py_3_14)]` and below it the
namespace lookup, so neither is dead code on the other.
The invariant is equality with the call, hint for hint and error for error, for
every class whose bases are on its `__mro__`: the Rust interpreter tests compare
the two on the interpreter the coverage lane builds
(`postponed_annotations_are_the_hints_get_type_hints_returns` in
`crates/valgebra-py/src/build/tests.rs`, over every way a name is bound), and
`tests/test_classes.py` compares the validators on every interpreter the matrix
runs.

```bash
uv run --no-sync python scripts/perf_gate.py --against HEAD~1 --binding-annotated --binding-object
```

**A dataclass's fields are read as `dataclasses.fields` reads them.** The call
is `tuple(f for f in cls.__dataclass_fields__.values() if f._field_type is
_FIELD)` on every supported interpreter, PyPy included, and running that
generator in Python is 15% of compiling a fifty-field dataclass.
`fields_as_declared` in `build/classes.rs` takes the same steps in
the same order -- the table's values, each kept by identity with the marker
before any name is read -- and the call answers wherever a step does not read as
its own: a table that is not exactly a `dict`, a `dataclasses` with no marker.
`a_dataclass_declares_what_fields_returns` holds the reading to the call.

**A module is a handle too.** `dataclasses.fields` is asked of a handle held
after the first dataclass a build reads, and *only* after one: importing
`dataclasses` pulls `inspect`, `copy` and `functools` in with it, and the
tracked objects they leave behind are walked by every later garbage collection.
Whether a class is a dataclass is not asked of the module at all.
`is_dataclass` in `build/classes.rs` reads `__dataclass_fields__`, which is the
whole of `dataclasses.is_dataclass` once its argument is a class, so a schema
naming classes and no dataclass leaves the module unimported
(`test_a_class_that_is_no_dataclass_leaves_dataclasses_unimported` in
`tests/test_classes.py`). `numbers.Number` -- the register both a
multiple-of's remainder and an order bound's comparison follow -- is held the
same way, and for the ordinary reason rather than that one: written as an import
it asks `sys.modules` and decodes two names **per bound**, which a fifty-field
record of `Annotated[int, Ge(0)]` pays fifty times. A bound of exactly `int`,
`float` or `bool` is a number without asking: `numbers` registers those types
and an ABC keeps what it registers, where the question runs
`ABCMeta.__instancecheck__`, a Python function, once a bound -- 15% of compiling
that record. A subclass is asked, because the ABC also reads a value's
`__class__`, which a subclass may answer with code. The table of loaded modules
is held the same way (`loaded_modules` in `build.rs`): a `TypedDict` from 3.15
asks it for its implementation's `NoExtraItems` sentinel once per class, and an
import of `sys` there is 12% of compiling a three-field one, and of one built by
`typing_extensions` on every release.

## What a parametrized form says

Dispatch steps 8 and 10 take anything with a typing origin, and read the origin
before the arguments. The origins are compared by identity against the forms
resolved once, at the first build — `typing` is imported once, not once per
node — and a form this frontend does not know is a refusal rather than a guess.
One unknown origin is refused by name: `Validator[int]` is the alias the class's
`__class_getitem__` builds for a static checker, and its origin is `Validator`
itself, which no schema reads. The arm sits after every container, union,
`Literal` and `Callable` arm and before the field qualifiers, whose origins it
never matches, so a form that builds never reaches it.

**A generic alias applied is its body with the arguments in place.** The last
origins asked are a PEP 695 alias, then the refusal of an `Unpack` origin,
`typing`'s or `typing_extensions`' (`build_applied_alias` in `build.rs`), and
last a generic `TypedDict`, dataclass or named tuple class, built as the class
with its parameters bound to the arguments (`bound_hints` in
`build/classes.rs`); so a form any other arm reads pays nothing for them. The runtime keeps the alias, its parameters and its body, and
checks none of them: `Pair[int, str]` builds. So the arm refuses a parameter
that is no `TypeVar`, asked by exact type, which is one comparison and is
what every type variable either module builds is; counts the arguments
against the parameters; fills a missing one from its default, which may name
an earlier parameter; and makes the body again of its parts, each parameter
replaced by its argument (`substitute`). The body is not indexed, as `typing`
substitutes: a generic class or alias written bare lists parameters of its own
in `__parameters__`, the same `TypeVar` objects where a module shares one, so
`list[Box] | dict[str, T]` indexed by `str` applies `Box` to `str`, and PEP 696
gives a bare `Box` its defaults
(`test_an_alias_written_bare_is_one_applied_to_its_defaults` in
`tests/test_generic_aliases.py`). A union is made by `typing.Union` and not by
`|`, since `3 | 4` is 7. A string it would substitute is refused as the forward
reference it is. A string for a parameter the body does not name is never read,
and a form naming none of the alias's parameters is left as written. A bare
generic alias is its defaults, and refused naming `Pair[...]` where a parameter
has none. Bounds and constraints are not read.

**The forms are resolved without waiting on another thread's import.** On 3.15
`typing` serves `ForwardRef` through its module `__getattr__`, which reaches
`annotationlib` through a lazy import, and the interpreter resolves a lazy
import holding its global import lock while it waits for the module. A thread
importing `annotationlib` at that moment -- `dataclasses` and `inspect` both do
-- needs that lock for the imports the module's body makes, so the two wait on
each other for good, and the process hangs at its first build. `forms` imports
`annotationlib` itself before it reads `typing`, where the release has it, and
reads `ForwardRef` out of it: an ordinary import waits on the module's own lock
alone, and once it returns every lazy import of the module finds it loaded.
`test_the_first_validator_builds_beside_a_thread_importing_annotationlib` holds
the import open in a fresh interpreter while the first validator builds.
The defect is the interpreter's, and `forms` closes only the frontend's own way
into it. `typing` resolves its lazy `annotationlib` wherever it uses it -- a
`NamedTuple` or `TypedDict` class statement, `get_type_hints` -- so a program
that does one of those on one thread while another imports `annotationlib` for
the first time hangs on 3.15 with no valgebra in it, and the frontend's own
first import of `annotationlib` can be the second of the two, as an import of
`dataclasses` can. Importing `annotationlib`, or anything that imports it,
before a program starts its threads takes the race away. [The testing
page](testing.md#the-bindings-own-corpora) has the reproduction, the hang it
makes of the interpreter corpora and the stacks that name it.

`Union` and `X | Y` are the same origin in two spellings and build the same
node. `Literal` interns each argument as a constant, and refuses a type, a list,
a dict or a set: the typing spec allows `None`, an enum member, or an `int`,
`bool`, `str` or `bytes` value, and a type or a container there would be read as
a schema of its own rather than as a constant (`refuse_unhashable_literal` in
`build/generics.rs`). A typing form is refused the same way, with the words for
a form (`refuse_literal_form`): read as schemas, `Literal[list[int]]` would
build `list[int]`, `Literal[NewType("U", int)]` `int`, and a validator its set.
The constants the spec allows, an exact builtin scalar and a member of an
enumeration, are answered first and interned with no descent of their own
(`is_constant`, `hold_constant`), so a wide `Literal` asks none of the rest. The
refusal names the spelling that was meant. A constant the spec does not admit
there -- a float, an instance -- is read all the same, as the constant
`Validator(c)` reads it: the set is the same, the values of `c`'s type that `==`
it, and a static checker is what refuses the spelling.

A `tuple` reads its arguments as a *shape*: `tuple[int, str]` is a fixed
sequence of two, `tuple[int, ...]` is a homogeneous one, and `tuple[()]` is the
empty tuple. `Unpack[Ts]` and `*tuple[int, ...]` are the same unpacking in two
spellings. A shape is a fixed prefix and then a repeating tail, so nothing may
follow the tail and a tuple cannot begin with `...`; both are refused by naming
the spelling that was meant. An unpacked fixed tuple splices its arguments,
which `build_tuple` reads off a worklist as the carrier's own, so a star or a
`...` inside a splice is read as it would be in its place. A `...` repeats the
one element written before it in its own tuple, so one after a splice is
refused. An unpacked tuple anywhere but a tuple's arguments is refused in both
spellings (`unpacked_outside_a_tuple`): read as a type, `*tuple[int]` is
`tuple[int]`, which is not what either static checker reads. An unpacked
operand that is a `type` alias is read through it (`alias_value` in `build.rs`,
which an applied alias's substitution shares with `build_applied_alias`), and
through every alias it names, a cycle of aliases standing for no form. A splice
remembers the alias it came through, and a splice reached through an alias
already open on the worklist is refused: `type Rec = tuple[int, *Rec]` holds
itself, and read on, the worklist would never empty.

Five origins are read as containers — `list`, `set`, `frozenset`, `dict` and
`tuple` — and their arguments become element and key types. A parametrized
`collections.abc` generic other than `Callable` is **refused**, not read:
`Sequence[int]` names a protocol whose instances a check cannot enumerate
without consuming them, and the bare abstract class is available as an
`isinstance` atom instead ([the API page](../reference/api.md) records the refusal).
`Callable[...]`, from either module, is read as the bare `Callable` atom: a
callable's parameter and return types cannot be read at runtime, so the
arguments are dropped and the schema asks only `isinstance(x, Callable)`.
`dict[K, V]`'s two are read by name rather than by position, because the two
transposed is `dict[V, K]`, which typechecks and validates real values.

The two **native literals** are read here too, because they answer the same
question: `[A, B]` is the fixed-length list, which `typing` cannot spell, and a
`dict` literal is a record — string keys are named fields, with `"key?"` for an
optional one, and any other key is a schema governing the rest. The `?` is the
literal's one presence marker, so a `Required` or `NotRequired` on a field,
read through `Annotated` and `ReadOnly`, is refused naming the key's spelling
(`refuse_a_presence_qualifier`): unwrapped as a qualifier is everywhere else,
`{"a": NotRequired[int]}` would require `a`. The reading stops at
`MAX_QUALIFIER_DEPTH` wrappers and refuses the field there as nesting too deep,
since built, the field would drop a qualifier it did not reach. A class, a
builtin alias, an `X | Y` and a compiled validator are no qualifier, and are
told by their exact type before the `get_origin` call a qualifier needs: that
call answers `None` for each of them, which
`test_a_validator_field_is_no_qualifier_as_get_origin_reads_it` in
`tests/test_records.py` holds for the validator. A tuple literal
and a set literal are refused rather than accepted, since `tuple[A, B]` and
`set[T]` already spell them and two spellings for one set is a fork. The frozen
siblings need arms of their own: a `frozenset` is not a `set` and, on 3.15, a
`frozendict` is not a `dict`, so without one each falls through to the
constant reading and becomes a schema admitting that one object. A frozen set
literal is refused for the reason above; a frozen dict literal names a record
of frozen dicts, a set no node reaches (below), and its refusal names the two
schemas that admit a frozen dict whole.

**A `frozendict` is a `Mapping` and not a `dict`.** The record and mapping node
denotes dicts (`ir.rs`), so `dict[K, V]`, a record and a `TypedDict` refuse a
`frozendict` value, and the bare `collections.abc.Mapping` atom admits it.
`frozendict[K, V]` names a set of frozen dicts, a carrier the node set does not
have, and is refused as an unknown origin rather than read as `dict[K, V]`; the
algebra change it would take is refused in [the schema IR page](schema-ir.md),
"Refused, and the test each one fails".
`test_a_frozen_dict_is_a_mapping_and_not_a_dict` in
`tests/test_frontend_forms.py` holds all three, on the interpreters that have
the type. A key
narrowed by a constraint is refused where "Three rejections that belong at
compile time" says why.

## Where an index acquires its meaning

One pool holds four kinds of object, so the slot means nothing until the frontend
says what it pooled. That decision is at the mint, not at the read:

```rust
lits.intern_const(obj)      // a literal's constant
lits.intern_class(ty)       // an isinstance atom
lits.intern_operand(bound)  // a comparison or multiple-of operand
lits.intern_predicate(func) // a user callback
```

Each returns its own index type. The private `intern` beneath them deduplicates
through a hashed map keyed by what the object is as a constant (`Constant` in
`constant.rs`), so compiling a wide `Literal[...]` or merging many validators stays
linear rather than quadratic:

| Object | Its key |
|---|---|
| an exact builtin scalar | its type and value, `0.0` and `-0.0` being one, which the pool holds as `0.0` |
| a value type of the standard library: `Decimal`, `Fraction`, a date type, `UUID`, an address, a path; `complex` and `range` | its `repr` |
| a `datetime` or a `time` of a zone other than a `timezone` | the zone's address, and the `repr` of the rest |
| a `tuple` or a `frozenset` | its items' keys |
| a bound method | its object and its function |
| `annotated_types.Not` | its callable's key |
| anything else | its address |

A key joins two objects only where every question asked of the one is answered as
of the other. The `repr` holds what an `==` does not read and a bound or a step
does: a `Decimal`'s exponent, so `Decimal("1.0")` and `Decimal("1.00")` stay two
constants, and a `datetime`'s `fold`. A class of the program's own is not asked for
its `==`, which may call two instances equal that call two functions, and a list, a
set or a `bytearray` can differ from its equal a line later. A `nan` equals nothing,
and a subclass writes its own `==`. Each of these keeps its address, which is stable
because the pool keeps every interned object alive.

**`==` and `hash` read the same constants.** `same_constant` is two objects of one
key, asked without the key where a type's own `==` reads all its `repr` writes, and
`hash_constant` agrees with it. So composing a validator with one equal to it folds,
two equal validators print one text, and neither question runs code of the
program's.

**A relation reads each validator's keys once.** Relating two validators pools
the other side's constants into a pool seeded with the subject's, and reading a
key reads the constant out of the interpreter -- for a string, a copy of its
text. A validator keeps the keys of its own pool, as `PoolKeys`, from the first
relation it is a side of; a pool seeded from them shares them rather than
rebuilding them, and keeps only the constants new to it in a map of its own.
Composition -- `union`, `|` -- reads the keys a relation has kept where there
are some, reads the rest fresh, and keeps none (`compose` in `build.rs`), so a
validator nobody relates carries nothing for it.

**A pool of a few constants reads no key.** Two objects are one constant exactly
where their keys are one, which `same_constant` answers of the objects, so up to
four constants are compared with a new one and the keys of all are read at the
fifth (`Pool::intern_unkeyed`). A wide `Literal` says how many are coming and reads
them from the first. The slot is the same either way:
`a_pool_that_reads_no_key_pools_as_one_that_holds_them` asks pools of nought to ten
constants of every kind.
`a_pool_seeded_by_shared_keys_pools_as_one_seeded_by_rebuilding` holds the two
seedings to one answer.

## Three rejections that belong at compile time

**A typing construct that carries no runtime value** — a `TypeVar`, a
`ParamSpec`, a bare `Final` or `ClassVar`, a bare `Annotated`, a
`dataclasses.InitVar[T]` — is refused rather than interned as a
literal. Interning it would produce a schema that admits only objects equal to
the TypeVar, which is almost nothing, and the user would see a validation failure
instead of a compile error.

**A zero divisor, and a bound or step Python cannot apply.** `MultipleOf(0)` is
unsatisfiable and checking it would divide by zero at validation time, so the
error is raised where the schema is built. A complex bound or step, and a
`Decimal` step over a float base, name the empty set the same way: Python raises
on `1 >= 0j`, `4 % 2j` and `1.5 % Decimal("0.5")`, and the walk reads a raise as
a refusal. The complex ones are refused whatever the base, as `nan` is
(`refuse_unordered_bound`, `refuse_complex_step`); the `Decimal` one by the
step group `carries_division` reads beside the base. A marker equal to a real
one -- `MultipleOf(2 + 0j)`, `MultipleOf(Decimal("0.5"))` -- is the one `typing`
hands a later equal spelling, so its refusal says how that marker arrived. A
truth value in a length marker is read instead (`MinLen(True)`), because the
value it holds reads as the length it equals; these hold no value Python divides
or orders by.

**A map key narrowed past a language of `str` keys.** A clause's key says which
keys it governs, and a map reads that as whole *kinds* of key, the constants a
`Literal` names, or the words a pattern or a length of a `str` spells. Those words
are a regular language because the engine refuses the backreference that would take
them past one, so a complement and an intersection of them are languages too. They are
held by a split of the map's `str` part, the partition of a quasi `K`-step function
being any finite one [Cas23, Def. 4.6], and two clauses that overlap read the join
of their values on the common refinement of their keys. `Annotated[int, Gt(0)]`, a
word's order bound and a callback name part of a kind no language holds, so
`checked_key` refuses them where they are written, and the mapping is checked by a
predicate beside it. The set representation would not misread such a key: it reads
a clause's key as a cover or a language and declines the whole map where the key is
neither (`narrowed_cover` in `descr/lower.rs`). What the refusal keeps is the rest
of the map. A map keyed by `str` and met with a predicate over the mapping is a set
the decision still reads, its key check a conjunct it sets aside, so it stays below
`dict[str, V]` and is empty beside a record giving one of its keys another value. A
map keyed by a callback would leave every relation over it to the structural rules,
each of which reads a clause's key -- the keyed-map rules in `decision/records.rs`,
the readings and the emptiness beside them -- and each would have to be shown to
decline, or to ask the relation, for a key that is no language.
A proposal starts from that reading and from
`test_a_key_narrowed_past_a_language_is_refused` in
`tests/test_heterogeneous_maps.py`, which holds the refusal and the recipe's two
relations. A meet is
read whole before it is refused for a member: a length or a pattern over a base
wider than `str` holds part of each other kind, and a member holding none of a
kind reads that part away, so `intersection(str, Annotated[object, MinLen(2)])`
keys the words of two symbols or more. `checked_key` asks it of the set
representation's own reading of a key (`reads_as_words` in `descr/lower.rs`),
which a map splits its `str` part by, so a meet the guard admits is one the
decision reads. A reference
reads as its definition there, so a recursion with such an arm is refused as a key.
A key that is the definition being built is a back edge whose body does not exist
yet where the key is read, and reaching it would mean a scan of the finished body at
the tie for the keys that name it, in `recursive` and in `tie_alias`; it builds, the
walk reads it exactly, and a relation over it declines where the partition would
decide. That admission is the guard's limit, a body it cannot read where it stands,
and not a reading a narrowed key could share.

The same principle governs the regex: the pattern is compiled and anchored at
build time, so an invalid expression fails at construction rather than at first
validation. The anchors are put around the parsed pattern (`check/pattern.rs`)
and not around its text: `a)|(b` does not parse, and its text wrapped in a group
closes that group and opens one the wrapper closes, so its alternation would
escape both anchors. A pattern this engine compiles and `re` reads as a
different set is refused before the compile: `reject_reserved_class_syntax` in
`build/dialect.rs` refuses a character class carrying `--`, `&&`, `~~` or a
nested `[` other than a POSIX class, one whose first member is a `-` or a `]`
that starts a range to `re`, a space or a `#` inside a class under verbose mode,
and outside a class the escapes `\<`, `\>` and `\b{`, which this engine reads as
word boundaries and `re` as the characters, a `+` after a quantifier, which `re`
reads as possessive, and a count holding whitespace or a verbose comment, which
`re` reads as text, each named by the reading this engine would give it. Under
verbose mode it refuses whitespace past ASCII's, which `re` keeps, and a comment
a `\` carries past its line to `re`. A quantifier on a quantifier or on an
assertion, which this engine reads and `re` refuses, is refused in `re`'s words,
"multiple repeat" and "nothing to repeat" (`Before` in the same module holds
what stands before a quantifier). A count is read by this engine's grammar
(`counted`), so a brace it refuses at the parse is left to the parse rather than
called a count. The rule is that a pattern that builds is one `re` compiles to
the same set, but for what the refinements page lists, and
`tests/test_regex_dialect.py` holds it with `re` as the oracle: over every
pattern of three tokens where the grammars are closest, and over drawn ones
(`test_a_pattern_that_builds_is_read_as_re_reads_it`).

## numpy's generic is the class met with a record

`numpy.ndarray[S, numpy.dtype[T]]`, and `numpy.typing.NDArray[T]`, the alias numpy
writes of it, denote the instances of the class whose `shape` is in `S` and whose
dtype reads as `T`'s does: its `kind` and, for a scalar of a fixed width, its
`itemsize`. Both are attributes, so `build_array` in `build/generics.rs` writes the
`Instance` met with the `AttrRecord` a `Protocol` over them would, and adds no node.

**By kind and width, and not by `dtype.type`.** A dtype's class is a constant no set
holds, so a record over it decides nothing: two scalar types would not read apart.
And it is the wrong reading. `numpy.int64` and `numpy.longlong` are one element under
two classes where the platform makes them one width, and a byte order is storage.

**Nothing is imported.** The class is known by identity in `sys.modules`, as
`is_pattern_marker` knows its two, so a form naming it means numpy is loaded and a
class of that name elsewhere is refused with every other generic. `numpy.dtype` is
called once per form, at build, and `kind` and `itemsize` are then read by name off
what it makes, as `pattern` and `flags` are off a compiled pattern. That stands with
"an attribute name is no protocol": the rule refuses a name read off an object nothing
identified, and these two objects are identified first.

What names no array is refused rather than built empty: a shape that is no tuple, an
argument that is no `numpy.dtype[T]`, and an abstract scalar type, of which
`numpy.dtype` makes no dtype. An element bound is not read: the element set is a
generator of its own, refused on [the schema IR page](schema-ir.md).

## Recursion is tied by `recursive` or by an alias

A class whose own type appears in its fields is recursive, and the frontend
refuses to chase it. `ClassScope` in `build.rs` holds each class whose fields
are being built on `OPEN_CLASSES`, with its type arguments and the count of
aliases open where its fields began, and refuses a class reached again under
equal arguments at that same count, with a message naming `recursive(...)` as
the way to express it: no alias opened in between, so the same hints are built
again and nothing ties the cycle. Reached at a higher count, the class is read
inside an alias opened since, and is built once more; its fields reach that
alias again while it is open, which is the alias's back edge, so `Box[Tree]`
with `type Tree = int | Box[Tree]` ends there. The count is a stack height, so
an equal one means no alias opened since rather than the same number opened
elsewhere. A class reached under other arguments is another build, and the
depth bound refuses one that never repeats, cleanly instead of overflowing the
native stack.

A PEP 695 alias is its own binder, so the fixpoint it names needs no call.
`tie_alias` in `build.rs` stands a token for the alias while its body is
built, turns every occurrence of the token into a reference to the definition
the body becomes, and refuses a body in which the alias occurs outside a
structural constructor, since `type X = int | X` names no set a value settles.
An alias that never names itself builds its body and no definition. A plain
alias is one object, found again by its address in `OPEN_ALIASES`. A generic
one applied is a fresh object at every read, so it is found by its alias's
address and its arguments, compared by Python equality: the body `Tree[int]`
substitutes to names an equal `Tree[int]`, and one alternating its arguments
meets the first list again an unfolding later. An alias applying itself to an
argument that nests one of its own parameters meets a new list at every
unfolding, so no key repeats; `refuse_a_growing_argument` refuses the body
before it is built, by mypy's rule, rather than leaving it to the depth bound.

## A shared part is built per use, and held to the node bound as it is

An annotation names a class, an alias or any annotation object once, and the
frontend builds it once per place it is named: `build_typed_dict` reads a
class's hints and builds every field on each call, so a non-recursive class is
its schema inline at every reference. A definition instead would change `==`
and `repr`, and a reference lowers to the bottom under a complement, so the
relations would decide less. The cost is that a part shared through several
levels is a tree whose size multiplies with each, and `Validator::checked`
measures a schema only once one `Validator(spec)` call has built all of it.

So the build holds what it has built to `MAX_SCHEMA_NODES` as it goes
(`BuildGuard` in `build.rs`). Each descent's result replaces the parts it was
built from, so the count is every finished part still waiting for its parent,
and a descent that finds it past the bound refuses -- the step after the one
that passed it, which leaves a crossing at the last step to `checked`. What a
result counts for is chosen so the count never passes what `checked` counts:

- **Its leaves.** A leaf counts one and a result built from parts counts them,
  so an alias or `NotRequired[...]`, which passes its one part through, does
  not count it twice -- a count of one per descent would, and would refuse a
  wide record of them that the bound admits. A compiled validator named in an
  annotation is one descent and counts every node of its schema: where its
  constants and definitions keep their places the schema is the operand's own
  handle, and the count is the one `Validator::checked` took of its root
  (`Validator::root_nodes`), so a validator nested into another is not walked
  again for it; a schema the composition remapped is counted by a walk.
- **Its nodes, past as many descents as the bound.** A count of leaves leaves
  out the containers above them, and a chain of containers named from many
  places builds many more nodes than leaves; from that point each result is
  walked and counts exactly. A build with fewer descents never walks.

A part a fold drops -- a member a union absorbs into `Any` -- still counts
toward the union that dropped it, which is the one way the count passes what
`checked` would read. The cost is a few instructions a descent, which
`scripts/perf_gate.py --binding-build` reads as +1.64% on a fifty-field
record. A placement reading the result where it is handed back costs that
shape above two percent -- the result's copy, or a second call frame -- which
is why the count is kept beside the result rather than read off it, and the
dispatch is inlined into the descent every build takes. A build that walks its
results reads through a second copy in a frame of its own: two copies in one
frame are two sets of slots in every unoptimized descent, and the 129-level
chain at the depth bound then needs 2,146 KiB of stack on 3.11, past the 2 MiB
a test thread is given, against 1,673 KiB with one.

The counts are a build's own. Every entry a caller reaches begins one through
`build_root`, which sets the thread's counts and open aliases aside
(`RootScope` in `build.rs`) and hands them back when it ends, so a validator an
annotation constructs while it is read -- a predicate built in a field's
metadata -- is measured on its own, not against the build around it.

## Refused, and the test each one fails

A proposal to read a form another way starts here. Each row says what it
fails, not that it was turned down.

**Reading a dataclass or a `NamedTuple` as its class alone.** The typing spec
names a class's type by `__class__`, and every runtime checker answers a held
instance by `isinstance`, so the reading has precedent. It turns every verdict
on an ill-typed instance from refuse to accept, which is a correct answer
regressing: `test_the_class_alone_admits_an_instance_whatever_its_fields_hold`
in `tests/test_classes.py` holds `Validator(Box)` to refusing `Box("x")`. The
class alone is `instance_of(C)`.

**Reading a class applied past its parameters as the class bare.** `tuple`'s own
`__class_getitem__` takes any arguments, so `Point[str]` is an alias for a
`NamedTuple` declaring no parameter, and `Scopes::of` read the arguments its
parameters name and dropped the rest: `Validator(Point[str]) == Validator(Point)`,
and `Point("s")` refused against the `str` it was given. Every other count a
class takes is refused by `typing` at the subscript, and an alias's surplus by
its name. `test_a_class_applied_past_its_parameters_is_refused` in
`tests/test_generic_classes.py` holds the refusal.

**A marker that widens: `Annotated[Box, Nominal]`.** pydantic's `InstanceOf`
is this shape. Metadata here narrows its base or is ignored, so `Annotated[T,
...]` is never wider than `T`: `test_a_validator_in_the_metadata_is_met_with_the_base`
and `test_a_refinement_is_its_base_narrowed_and_a_predicate_is_opaque` in
`tests/test_refinements.py` are the two halves. The frontend would also have to
read the metadata before the base it qualifies, against the order above, and
mypy, pyright and ty all read the form as `Validator[object]`, where
`instance_of(Box)` reads as `Validator[Box]`.

**A transform: `Validator(Box).nominal()`.** A term rewrite, and one the IR
cannot define: dropping "the record the class brought" needs to know which
record that was, and a record built from two classes is one interned node
(`a_node_built_twice_is_one_node_in_every_family` in
`crates/valgebra-core/src/ir/intern/tests.rs`). A rewrite of the records a term
writes is no function of the set either, which is what refuses a method that
opens them ([the schema IR page](schema-ir.md)).

**A mode: `Validator(spec, fields=False)`.** Two readings of one annotation,
chosen per call, so a nested schema could not mix them (`list[A | B]` with `A`
read one way and `B` the other) without nesting validators.
`tests/test_form_ledger.py` holds every tabulated form to one reading, and a
mode would give each class row two.

**Ignoring a decorator function in metadata.** `dataclasses.dataclass` or
`typing.final` written in metadata is called, and refuses values it was never
written to judge. Telling one from a predicate needs a mark a function does not
carry: by module, a list of the modules whose functions are ignored also drops
the standard library's predicates, and by name it is a list without end.
`test_a_function_is_a_predicate_whatever_module_defines_it` in
`tests/test_refinements.py` holds `math.isfinite` and `str.isdigit` to the
predicates they are, beside `typing.final` read the same way.

**Reading a display in metadata as the record it spells, or refusing it.**
`Annotated[dict, {"a": int}]` reads as `dict`: a dict display spells a record where a
type goes, and in metadata it is metadata valgebra does not recognize, which the
typing spec says to ignore. Read as its record, it would narrow every schema a
documentation record annotates: `Annotated[int, {"description": "a count"}]`, the
integers, would hold no value, since no `int` is a `dict`. Refused, it would refuse
metadata pydantic, msgspec, beartype and typeguard each ignore. The record narrows
written as a validator, `Annotated[dict, Validator({"a": int})]`.
`test_a_display_in_metadata_is_metadata_and_a_validator_there_narrows` in
`tests/test_constraints.py` holds the display ignored beside the validator narrowing.

**Reading a callable where a schema goes, as its constant or as a predicate.**
As its constant -- the fallthrough's reading of any object -- the schema a
caller meant by `intersection(record, check)`, the record narrowed by the check,
is the record met with one function object: a set with no member, which the
decisions leave undecided, so nothing says so. As a predicate, the position is a
type's, where the typing spec's grammar has no production for a function, and of
the references msgspec and beartype refuse one there, typeguard ignores it, and
pydantic's `TypeAdapter(fn)` validates the function's arguments. A callable that
is no class is refused wherever a schema is read, naming `Annotated[T, fn]` and
`Literal[fn]`, and the `Literal` arm reads its arguments through
`build_constant`, which interns one:
`test_a_callable_is_refused_where_a_schema_is_read` and
`test_a_literal_names_a_callable_as_the_object_it_is` in
`tests/test_refinements.py`, and
`a_callable_is_no_schema_and_a_literal_names_it` in
`crates/valgebra-py/src/build/interpreter.rs`.

**Reading a marker where a schema goes, as its constant or as a narrowed
`object`.** The grammar of refined types writes a type as a base with its
refinement, and has no production for a refinement alone [JV20, Fig. 3.1, p. 10].
As its constant, `complement(Regex("rm .*"))` is every value but one marker, which
admits each string the marker names, and `is_empty()` of a meet with one is `False`.
As `Annotated[object, m]`, the base would be a guess: a pattern's is `str`, so
`complement(m)` would hold every value that is no string, which a rule about text
does not say, and a static checker refuses the position whichever is meant. Of the
references msgspec, pydantic and beartype refuse one there and typeguard ignores it.
A marker is refused wherever a schema is read, naming `Annotated[T, m]` and
`Literal[m]` (`is_marker` in `build/refine.rs`), and `Annotated[object, m]` is there
for a caller who means it: `test_a_marker_is_refused_where_a_schema_is_read` in
`tests/test_refinements.py`, and `a_marker_is_no_schema_and_a_literal_names_it` in
`crates/valgebra-py/src/build/interpreter.rs`. Metadata of another library, such as
`msgspec.Meta`, is an object this frontend does not know and reads as its constant.

**Reading a bare generic alias as its parameters' `Any`.** PEP 695 gives a
generic alias written without arguments "an implied type argument of Any,
which is rarely the intent", and a schema reading it so would admit every value
where its parameter stands. A bare alias whose every parameter has a default is
those defaults; one with a parameter no default stands for is refused naming
the application: `test_a_count_the_runtime_accepts_is_refused_by_the_aliases_name`
in `tests/test_generic_aliases.py` and
`a_generic_alias_is_its_body_with_the_arguments_substituted` in
`crates/valgebra-py/src/build/interpreter.rs`.

**Leaving a recursive alias whose argument grows to the depth bound.**
`type Nest[T] = T | list[Nest[list[T]]]` names no finite schema: no list of
arguments repeats, so no fixpoint ties it. pydantic recurses to a
`RecursionError`, beartype answers `False` to every value and typeguard `True`,
in silence; mypy alone refuses it at the definition, and its rule is the one
taken, before the body is built rather than at the depth bound, whose message
names a class: `test_an_alias_recurring_on_a_growing_argument_is_refused` and
`a_recursive_generic_alias_is_tied_by_its_arguments`.

**Substituting a `ParamSpec` or a `TypeVarTuple` parameter.** Each stands for a
list of types or a signature rather than for one type, and the schema language
has no form an argument list for one becomes: `Callable` checks callability
alone. An alias declaring one is refused by name:
`test_a_parameter_that_is_no_type_variable_is_refused`, and so is a generic
class applied, given a default for one, or written as a base applied:
`test_a_class_binding_a_list_of_types_or_a_signature_is_refused`. Read as a
parameter bound to one argument, `Row[int, str]`'s `tuple[*Ts]` was
`tuple[int]`. The form that would read it has to admit `{"a": (1, "a")}` in
`Row[int, str]` and refuse `{"a": (1,)}`.

**Reading `NotRequired` on a dict-literal field as the key's optionality.**
It is what a reader coming from `TypedDict` means, and it makes two markers for
one fact, the `?` and the qualifier, which can disagree: `{"a?":
Required[int]}` says both. The field is refused instead, naming the spelling
the literal has, and `test_a_presence_qualifier_on_a_literal_field_is_refused`
in `tests/test_records.py` holds both directions.

**A node for the class alone, or for the class with its fields.** Neither
passes the admission test of [the schema IR page](schema-ir.md): the first is
`Instance`, already a generator, and the second is a meet the algebra already
reaches. `test_every_variant_is_a_generator_a_representative_or_a_marker` in
`tests/test_closure_ledger.py` is the row a new variant fails until it has a
column.

**Reading a `TypedDict` field declared again with its base's type variable in
the subclass's scope.** `class Again(Base[int], Generic[P])` declaring `a: P`
reads `int` at `a`, the base's, where a dataclass of the same shape reads its
own `P`. A `TypedDict` holds its bases' annotations merged with its own body's,
on every release this crate builds for, so a field the subclass declares again
under the same `TypeVar` object and one it inherits leave the same record:
`IntBoxOf(Box[int], Generic[T])` inherits `a: T` and holds an `int` there,
which `test_a_type_variable_is_its_own_classs_parameter` in
`tests/test_generic_classes.py` holds. Reading the subclass's scope fails that
row, and refusing the shape refuses `IntBoxOf`. The typing spec does not let a
`TypedDict` subclass change a field's type, so the base's reading is the one a
class the spec allows gets.

**A refusal of its own for a form only `re` reads, such as `(?>...)`.** The
parse's words for an atomic group, a conditional or a named backreference are
"unrecognized flag", and a refusal naming the form would read better. What it
would change is the wording of a refusal the caller already gets, since the
scan in `build/dialect.rs` exists for the quiet direction, a pattern both
engines accept and read apart, and these reach no reading:
`test_a_form_only_re_reads_is_refused_by_the_parse` in
`tests/test_regex_dialect.py` holds each form the refinements page lists to a
refusal at the parse that names the pattern, and the page to listing it.

**Keeping a definition that never names itself, so a shared part counts once.**
A schema built from one part named in many places is a tree holding the part at
each, and past `MAX_SCHEMA_NODES` it is refused though it holds a few hundred
distinct parts. Kept as a definition, each use would be one node. Spelled through
`recursive`, the form fails `test_a_body_that_never_names_the_fixpoint_is_that_body`
in `tests/test_recursion.py`, which holds a body that never names the fixpoint to
that body, equal to it and rendered as it. Spelled any other way, it is read
through a reference, which the set representation unfolds once (`UNFOLDS` in
`descr/lower.rs`) and cuts past that to the top or the bottom by the side it
stands on, so the relations decide less on the schema it made buildable than on
one that fits inline. Where the parts multiply through exactly one of `n`
branches, which spells each branch `n` times, the size is the caller's to
remove: a branch proved disjoint from another needs no complement of it.

## The limit

**The frontend decides meaning; nothing checks it against the typing spec
mechanically.** A form compiled to the wrong node is a defect no gate in this
tree catches — the differential lane compares against pydantic-core and
jsonschema over the fragment where the semantics agree, with the divergences
enumerated in `tests/test_differential.py`, and that is the closest thing to an
external judge.

**A transposition inside one call is not closed by a type.** A clause's key
schema and value schema are both `Schema`, so `dict[K, V]` compiled with them
swapped would typecheck and validate real values. The frontend spells each
clause as the struct literal `MapClause { key, value }`, where a swap has to be
written out at the call site; [the type design page](type-design.md) records the
positional constructor the core keeps as the sharpest residual hazard in the
tree.
