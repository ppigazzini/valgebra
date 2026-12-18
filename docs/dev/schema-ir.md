# The schema IR

`crates/valgebra-core/src/ir.rs` owns the node set: what each node is, the
construction that keeps one canonical, and the questions a node answers about
itself -- its depth, its node count, whether a reference occurs under a guard.

`ir/intern.rs` owns the sharing: a member list, a field list, a clause list or
a child node built twice is one handle, held in a fixed per-thread table of weak
references. It is why two equal schemas built apart answer each other's
questions by pointer rather than by a walk, and why a rebuild that changes
nothing near the root does not copy what it did not change. The test that
decides sharing is **stricter** than the crate's structural equality -- children
must be the same allocation, and the two spellings of the top are two nodes --
so a caller cannot observe which handle it was given.

`ir/transform.rs` owns the rewrites: a schema into another schema with one
thing changed -- an index shifted into another validator's pool, a
self-reference resolved, a recursive definition unfolded once, a record opened,
a definitions table pruned of what nothing reaches. Every rewrite is written
against the child set `Schema::map_children` maps rather than against the
variants a second time, and none of them adds a shape: what a node denotes
is settled here, and a rewrite carries the denotation across a renumbering
rather than changing it.

`pruned` walks the tree only until it has reached every definition, since past
the last one the walk finds nothing a pruning reads: a validator holding no
definition is not walked at all. Every validator `Validator::checked` makes
passes through it, beside the measure that does walk the whole tree, so the
walk past the last reference would be a second pass that answers alike, and
only its cost tells it apart. `pruning_stops_once_every_definition_is_reached`
in `schema_tests.rs` holds the bound: a reference beside a tree of `2^64` nodes
held in sixty-four is pruned under a deadline.

## A node denotes a set of Python values

That is the whole frame, and every variant's doc comment states its set.
`Schema::Int` denotes every value whose real type is `int` or a subclass of it;
`Schema::Union` denotes the union of its members' sets; validation is membership
in the set the root node denotes.

Two consequences a reader needs before touching this file:

**Subtyping is subset inclusion, so `bool` is a subtype of `int`.** Python makes
`bool` a subclass of `int`, so `True` is an integer and `Schema::Int` admits it.
No value is carved out. `Schema::Float` is disjoint from `Schema::Int` for the
mirror reason: `int` does not subclass `float`.

**A `Literal` is its constant's exact type refined by `==`.** Python's `==`
conflates across types (`1 == True == 1.0`), so equality alone would make
`Literal[1]` admit `True` and `1.0`. Membership requires `type(x) is type(c)` as
well, which is what keeps the typing spec's distinction between `Literal[1]`,
`Literal[True]` and `Literal[1.0]`. For the spec's own `Literal` types that is
the one value `c`; for a float zero or a `Decimal` it is every value `==` joins
to `c` within the type, which
[the theory page](theory.md) states as a deviation with what it costs a
proof. The same-type test runs **before** `==`, so a value of another
type never reaches the comparison — which is why a raising `__eq__` is only
observable from an object of the pooled constant's own type. The set
representation reads the same set: the constant met with its builtin's
exact class (`Class::exact` in `descr/classes.rs`), which no class derives
from, so `Literal[5]` and an `int` subclass's 5 share no value there either.

## What fixes a node's carrier, and why it differs per node

A structural node denotes values of a *shape* held by some *carrier* — a Python
class. The four structural nodes -- the ones `Schema::guards_children` names --
fix their carrier three different ways, and the difference decides how large a
change is that widens one:

| node | how the carrier is fixed | widening it means |
|---|---|---|
| `Seq { container: SeqKind, shape }` | a **parameter** — `SeqKind` is `List \| Tuple` | another variant in an existing enum |
| `Coll { container: CollKind, element }` | a **parameter**, as above — `CollKind` is `Set \| FrozenSet` | another variant in an existing enum |
| `KeyedMap { fields, defaults }` | **the denotation** — the doc comment reads "Denotes dicts…", and there is no carrier field | giving the node a carrier it does not have |
| `AttrRecord { fields }` | **not fixed at all** — a record carries no carrier, and a class is a separate `Instance` atom met with it | nothing to widen; the two halves are already separate sets |

Read that table before answering "can valgebra express `Mapping[K, V]`" or "can
it express *any object* whose `.a` is an `int`". The first is no. The second is
a set in the closure, because the record carries no class -- which takes a
denotation, a membership rule and a set of relations, not a flag -- and a
`Protocol` spells it ("A spelling for the carrier-free attribute record",
below). The four nodes are not one mechanism seen four times, and what
a record without a carrier takes is the measure of widening any of the others.

## Whether to add a variant

Before the mechanics below, the admission test. **The node set is a minimal
generating set plus the representatives the normal form names** — that is the
definition, not a preference, and it is what makes "the algebra" a claim rather
than a collection.

Two columns, and a third for what is not a set at all;
`tests/test_closure_ledger.py` holds every variant to one of the three:

- a **generator** denotes a set no combination of the others reaches. `Int`,
  `Seq`, `Literal`, `Union`, `Complement` and the rest are here, and admitting a
  new one is the argument this section is about.
- a **representative** denotes a set the generators do reach, and is kept because
  the normal form has to name it: a fold lands on it, or the kind partition
  reads it as a kind's top. `Anything` is `complement(C) | C` for a class `C`,
  and what `A | ~A` folds to; `Nothing` is `complement(anything)`, `NoneType` is
  `Literal[None]`, which the frontend reads `None` and `Literal[None]` to alike,
  and `Intersection` is De Morgan of the other two. `Bool` is
  `Literal[True] | Literal[False]` and is kept for the second reason: no
  constructor folds to it, and `union(Literal[True], Literal[False])` stays that
  union, but `bool` is
  the `Bool` kind's top as `int` is `Int`'s, and the scalar region bitset names
  the kind by it. Each is checked against its derivation, in both directions, by
  that ledger.
- a **marker** is not a set of its own: `Ref` denotes the definition it points
  at, and `SelfRef` marks where a `recursive` body's back edge will go, resolved
  to a `Ref` before a validator is returned -- its doc comment gives it the empty
  set only where that resolution did not happen. Neither column above fits
  either, and the ledger names both.

The distinction is what keeps the claim honest. Read as "no node denotes a set
another reaches", the sentence is false of the five representatives; read as
this, it is a statement a test settles.

**"Reaches" is read through the relations**, the test a representative is
held to: a combination reaches a set when the relations prove the two equal.
Read extensionally the definition says nothing, since a `Predicate` over
`anything` denotes `{x | p(x)}` for every `p` and so reaches every set. The
relations do not prove an opaque predicate equal to another set, so a
combination through one counts for nothing. For the same reason the ledger
holds a generator apart from a derivation by a *refutation*: `is_equivalent`
answers `False` for a pair it cannot relate as well as for one it refutes.

So a proposed node is one of exactly two things:

1. **Its set is already in the closure of the existing atoms.** Then it is
   redundant: write it as a combination and add nothing.
2. **Its set is not.** Then it is an extension, and the case for it has to be
   that the algebra is *incomplete for its domain* without it — not that it
   would be convenient, and not that the code already computes something like it
   internally.

There is no third case. "It would be convenient", "a downstream user wants it",
and "the machinery is nearly there" are all case 2 arguing under another name,
and the only honest way to make them is to say which part of the domain is
unreachable without the node.

**The domain is the second half of the test**, and it is a real question rather
than a formality: valgebra exposes its algebra through standard Python typing
syntax, so a set that syntax can express and valgebra cannot is a completeness
gap, while a set only a bespoke combinator could name is not. Whoever owns the
algebra decides where that line sits; a page here records the decision, and
[the theory page](theory.md) already shows the form such a decision takes — the
map clauses may overlap where the paper's may not, written down as the
deviation `clauses-may-overlap`.

### What does not count as evidence

Three arguments look like they settle case 1 and do not:

- **"The behavior already looks right."** A `Validator` probe shows what the
  walk does. The walk can agree with a denotation by accident, and a node's
  denotation is what the doc comment in this file says.
- **"The implementation already computes it."** `build_object` computes
  per-attribute checks on its way to a class's instances, and that computation
  does not put "any object with these attributes" in the closure: what puts a
  set there is a node with a denotation and a membership rule, which is why
  `Instance` and `AttrRecord` are two nodes and a dataclass is their meet. A
  computation on the way to a set is not that set.
- **"It only changes which values a constructor sees, not the algebra."**
  Subtyping is defined from the denotation (`[[s ∧ ¬t]] = ∅`), so changing which
  values inhabit a constructor changes the subtyping relation. There is no lever
  that separates the two.

## Refused, and the test each one fails

These do not go in. Each carries the test it fails, so a proposal starts here
rather than at the beginning.

**A carrier for `KeyedMap`, so `Mapping[K, V]` and `Sequence[T]` build.**
Refused. It is a constructor extension, not an encoding change: `KeyedMap`
denotes dicts and has no carrier field, so supplying one changes the
constructor. Beyond the admission test, two costs specific to this one:

- The model `KeyedMap` is built from is recorded in
  [the theory page](theory.md) as a *quasi K-step function* — named fields
  plus a default per key type. No carrier appears in that description, and
  **none appears in the source either**, which the title makes worth saying
  out loud. Castagna's "struct" is an *access style*, not a
  carrier: the abstract defines one as a record "accessed by providing nominal
  keys", and [Cas23, §1] contrasts `r.key`, which raises where the key is
  absent, with `r[keyexp]`, which does not — one record value, two ways of
  reading it, one record type covering both. The word *nominal* there qualifies
  the **key**. Records and maps alike interpret as quasi-`K`-step functions from
  keys to values, and [Cas23, §4.5], where the paper weighs variations, considers
  overlapping key domains and row polymorphism and never a tag. So the model
  offers no reading of a carrier-indexed map, and that is established rather
  than assumed.
- The decision procedures this project sources decide maps **without** a
  carrier: Elixir's `Module.Types.Descr`, and the negated-map-atom decomposition
  for deciding a keyed map under negation. A carrier-indexed map is outside the
  fragment with a published decision, which is the part the completeness claim
  rests on.

**A frozen mapping, so `frozendict[K, V]` builds.** Refused on its cost. The
set passes the admission test: frozen dicts read by key and value are reached
by no combination -- `instance_of(frozendict)` reads no key, and
`collections.abc.Mapping` admits every mapping. Its form would be the frozen
set's: a parameter on `KeyedMap` naming the carrier, as `CollKind` names
`FrozenSet`, and a kind of its own in the descriptor's partition, so frozen
maps are decided against dicts and every other kind as frozen sets are against
sets. The kind is what the instruction gate (`scripts/perf_gate.py --against`)
refuses: every descriptor operation runs over one more part, and a complement
fills an absent map part with a fresh top, so relations that hold no frozen
dict pay for it -- +7.36% on length bounds asked of the sets, +3.92% on
relations asked of the sets, +2.13% on the matrix. The parameter without the
kind leaves the descriptor no part to lower a frozen map into, so every
relation holding one declines there, a frozen map against any other kind
included. It reopens with a descriptor that holds a kind's top without building
it, measured on its own first; `collections.abc.Mapping` and
`instance_of(frozendict)` are the spellings meanwhile, and
`test_a_frozen_dict_is_a_mapping_and_not_a_dict` in
`tests/test_frontend_forms.py` holds the refusal.

**A spelling for the carrier-free attribute record.** A `Protocol` is that
spelling: the node is in the closure — `AttrRecord` denotes exactly "any object
whose `.a` is an `int`" — and the frontend builds a protocol as the record of
its members with no class beside it ([the frontend page](frontend.md), "What a
class declares"). A protocol adds no node and no combinator: the annotation
form the typing spec gives for "an object with these attributes" is the
spelling, which is the surface rule.

**A spelling for the class alone.** `instance_of(C)` is that spelling: the
node is `Instance`, a generator the closure ledger holds, and a class that
declares fields -- a dataclass, a `NamedTuple` -- has no annotation reaching
its instances alone, since the frontend reads the class's name as the class met
with its declaration. The spelling adds no node. It is a combinator rather than an
annotation form because the typing form for "the instances of `C`" is `C`
itself, which the declaration reading takes, and the alternatives to a
combinator are refused in [the frontend page](frontend.md), "Refused, and the
test each one fails".

**A class-with-record node, so that a meet of two attribute-carrying classes
renders as its two classes.** Refused. A dataclass lowers to
`Instance ∧ AttrRecord`, and a meet of two flattens to four members, so
`repr(intersection(D, E))` prints the two classes alone as `instance_of(D)`
and `instance_of(E)` and the two records as `object(x=int)` forms no
constructor spells. A node holding the class and its record together would be
a representative -- the meet already reaches its set -- and a representative
goes in only where the normal form has to name it, which this one never does:
nothing folds *to* a class-with-record, and a meet's normal form is the flat
meet. `tests/test_closure_ledger.py` is the row it fails, since the node has
no column. The other repair, pairing at render time, fails
`a_node_built_twice_is_one_node_in_every_family`: an attribute record built
from two classes is one interned handle, so the IR carries no record of which
class a record came from, by design, and the renderer would have to ask the
frontend. The rendering is a limit, stated on the API page.

**An optional attribute on an attribute record.** Refused. `AttrRecord{x?: S}`
would admit every value carrying no `x`, beside every value whose `x` is in
`S`: that is `AttrRecord{x: S} | ~AttrRecord{x: anything}`, which the union and
the complement already reach, so it is no generator. Nothing folds to it, so it
is no representative either. No annotation asks for one: a dataclass field is
on every instance, and a protocol member is on every value of the protocol
(PEP 544). An `Attribute` therefore has no presence flag. A flag no frontend
builds is a state only a test can produce, and the walk, the lowering and the
subtype rule could disagree over it without any caller seeing.
`test_an_optional_attribute_is_reached_without_a_flag` in
`tests/test_closure_ledger.py` holds the derivation the flag fails on.

**A mark telling a top clause a list joined to from the one `open` writes.**
Refused. `{anything: anything}` with a mark would denote what it denotes without
one, so the mark holds no set of its own and is neither a generator nor a
representative, and what it serves is `close` reading a term, which a term
rewrite may do unmarked. A list a join would turn into that clause stands as
written, and neither other answer holds: two clauses over one key render as a
dict display that reads back as the last of them
(`a_rewritten_map_names_each_key_schema_once`), and closing the list to `{}`
takes out values a clause claims
(`a_clause_list_rewritten_twice_gives_the_term_once_did`).

**A node, a kind or a parameter for another value universe.** Refused where its
values embed in Python's. JSON's are what `json.loads` returns, so every JSON set
is a set of Python values below the JSON values' own top
([the universes page](../explanation/universes.md)), reached by the nodes as they stand, and case 1
of the admission test is what it fails: write it as a combination and add
nothing. `1` and `1.0` being one JSON number is no node either: every set a JSON
frontend builds admits both. A fact that decides less than it denotes, as the
integer spelled with a float does where a step reads it, is a gap in a decider
and is closed there.
`test_a_value_outside_the_universe_is_outside_every_set_below_it` in
`tests/test_universe.py` holds the reading.

**A step in decimal places over a float, so `0.07` is a multiple of `0.01`.**
Refused. `Annotated[float, MultipleOf(0.01)]` is Python's `%`, exact over the
binary float nearest each number, so `0.07 % 0.01` is not zero; and
`MultipleOf(Decimal("0.01"))` over a float is refused, since `%` refuses to mix
the two. The set JSON Schema's `multipleOf: 0.01` means, the floats whose shortest
decimal is a multiple of the step, is no remainder any value answers. A constraint
for it would read a float through its printed form, which no annotation spells, so
it is case 2 of the admission test with no domain behind it. A predicate reaches
that set, exact on membership and opaque to relations, and a `Decimal` base is the
spelling where the values are decimals.
`test_a_decimal_step_divides_integers_and_no_float` in `tests/test_constraints.py`
holds the mix the refusal stands on.

**A node counting the elements a schema admits, so `minContains` is a set.**
Refused. "One element in `S`" is the complement of `list[~S]`, so it is reached.
"Two elements in `S`" is not: `Seq` reads positions and one tail, and no
combination of them counts. That makes it case 2, and the domain half is what it
fails: no annotation spells a count, and what asks for one is a keyword of JSON
Schema's that none of JSONSchemaBench's 9,558 schemas uses, at commit
`9a94995b9279`. A node would reach every exhaustive match in both crates for a
set a predicate reaches, exact on membership and opaque to relations.
`test_one_element_is_a_complement_and_a_count_is_a_predicate` in
`tests/test_universe.py` holds both halves.

**A node for distinct elements, so `uniqueItems` is a set.** Refused. "No two items
equal" names an equality, and the one JSON Schema means is neither Python's nor the
algebra's: `[1, 1.0]` repeats an item under JSON's, which makes two numbers equal by
value, and `[1, True]` does not, a boolean being no number. Python's `==` repeats an
item in both, and a literal's equality, `type(x) is type(c) and x == c`, in neither.
A node over one of them denotes a set the keyword does not, and a node taking the
equality as a parameter is a second algebra. Nor would it carry a procedure:
inclusion is complete for JSON Schema's other operators [BBC+26, §1, p. 2], and with
this one it is past tree automata and decided by no implementation
[BBC+26, §2, p. 2], so every relation through the node would decline as a
predicate's does. A predicate states JSON's equality exactly.
`test_distinct_elements_name_an_equality_and_are_a_predicate` in
`tests/test_universe.py` holds both halves.

**A node for an array's elements, so `Annotated[NDArray[float64], Ge(0)]` reads every
element.** Refused on the demand it has not shown and the cost it has not paid. The set passes the admission test, since "every element belongs to `E`" is no
attribute a record reaches and a predicate counts for nothing. Its form would be a
quantifier as `Seq`'s tail is, over a kind holding dtype, shape and element as a
product, and the kind is what the instruction gate read +2% to +7% on when a frozen
mapping asked for one, above. A carrier per dtype, since `float32` elements are
single-precision points; a refutation no decider can name a value for; and a buffer
reader under `forbid(unsafe_code)` that copies a strided view: each is its own measured
decision. It reopens with a measured demand and that gate reading. A predicate is the
spelling meanwhile, and `test_an_array_element_bound_is_a_predicate` in
`tests/test_numpy_generic.py` holds it. One adopter's robot stack asks for per-index joint
limits on a `float32` command: a demand reported, with no corpus count and no gate reading, so
the refusal stands, and [the recipe](../get-started/recipes.md#joint-limits-on-a-numpy-array)
spells it.

**A meet of refinements of one base folded in the constructor.** Refused.
`Annotated[int, Ge(1)]` met with `Annotated[int, Le(9)]` and `Annotated[int, Ge(1),
Le(9)]` are one set, and the fold makes them one term. It takes away the members a
rule reads: `A <= (A & ~B) | (A & B)` stands on the `A` in each branch, and with `A & B`
folded the law read undecided 58 times over 64,000 seeds, 64 answers lost against 28
gained. It also breaks the associativity of the meet's own normal form,
`(A & B) & ~A` not folding to `nothing` where `A & (B & ~A)` does, unless the
complementary-pair law reads a constraint subset. Read as a further reading in
`intersection_verdict` it gains 54 and loses none, so that is what stands
(`one_refinement_of`), and a relation asks the one refinement after its other readings of
the meet.

**Records keyed by a non-string.** Refused. A record's fields are named by
strings, and arbitrary keys are a different labeling than the record model
assumes.

**Folding `A & ~A` to `nothing`, and `A | ~A` to the top, when `A` carries a
`Predicate`.** Refused, and the row it fails is this one:

```python
import itertools
from typing import Annotated

import annotated_types as at

from valgebra import Validator, complement, intersection

flip = itertools.count()
predicate = Validator(Annotated[int, at.Predicate(lambda _: next(flip) % 2 == 0)])
meet = intersection(predicate, complement(predicate))
assert not meet.is_valid(1)  # the two calls disagree, and the meet refuses
assert meet.is_valid(1)  # the same expression, the same value, the other way
```

The complement laws are laws about *sets*: `A ∩ ¬A = ∅` holds because a value is
in `A` or it is not, once. A predicate is user code, so the two occurrences of
`A` in that expression are two calls, and a predicate that does not answer from
the value alone gives different answers to them. The value above is admitted by
the meet, and the dual `A | ~A` rejects a value it would have to admit — so
folding either would claim emptiness of a schema that admits values, which is
the one direction this project's soundness argument does not survive.

`denotes_a_set_within` is where the refusal lives, and it refuses the same way
for a `SelfRef`, for an `Instance` the bindings will not vouch for, and for a
reference no definition resolves. `Regex` folds, because a pattern is a function
of the string. The cost is completeness on a schema nobody can decide anyway, and
`tests/test_combinators.py` pins the witness so the fold cannot be added back by
someone reading only the law. An attribute record, a literal, a bound, a length
and a step fold because Python's rules ask each of them for one answer about a
value. The trust base assumes it ([the soundness page](../explanation/soundness.md)), and
five known-unsound tests pin what a value breaking it is answered.

Two ways around the refusal are refused with it, each by the same test. **A
caller's word that a predicate answers from its value alone**, a flag on the
marker or a wrapper around it, would have `denotes_a_set_within` take the
predicate for a set. The trust base is what Python's rules ask of an atom, and a
caller's word is not one of them; a metaclass's `__instancecheck__` is declined
on the same line. Given to the alternating predicate above, the word folds the
meet to `nothing`, and `test_a_predicate_does_not_fold_against_its_own_complement`
fails on the value a walk admits. **A cache of a predicate's answer for the
length of one walk** would make the meet empty on every walk, so the fold would
hold of each. It changes what a predicate that does not answer from its value
alone observes, which [the refinements guide](../guides/refinements.md#predicates-the-slow-path)
refuses for the walk as a whole, and the same test fails on its witness, which
no walk would then admit.

**A method that reduces a schema.** Refused. Construction settles the lattice
laws -- see "Which laws construction settles" below -- so the schema a caller
holds already *is* the normal form a reduction would give: `repr` shows it,
`==` compares it, and a reducing method is the identity under another name.
What one would fold beyond the laws -- a meet of disjoint kinds, a join
covering every region -- is a decision, and the relations make it without
rewriting the term. `test_no_method_reduces_a_schema` in
`tests/test_public_surface.py` fails if one named `simplify` is added.

**An `open` or a `close` of the placeholder, held until its builder returns.**
Refused. Held as a marker and rewritten once the definition exists, it would
give the reading after the builder everywhere. It is a third build marker, and
`AGENTS.md` admits two, `Ref` and `SelfRef`; the case for a third would be a set
no spelling reaches without it, and each is reached in two calls. The fixpoint
of a body that opens its placeholder is the body around the fixpoint already
opened: `recursive(lambda t: union(None, {"k": t})).open()` built first, then a
record holding it. `test_what_opening_a_placeholder_meant_is_written_another_way`
in `tests/test_recursion.py` builds it.

**`open` and `close` stopping at a reference, as a declared class's openness
does.** Refused. pydantic's `extra` and msgspec's `forbid_unknown_fields` are
settings of the class declared, and an open model holding a closed one refuses
an unknown key inside it. Read so, `open` would need no definition and no
builder would have to refuse it, but it would tell a fixpoint from its
unfolding: the fixpoint's root is a reference, so it would come out as it went
in, while its unfolding opens the outer record. That breaks the equirecursive
reading [AC93, §3.2], under which a reference is the definition it names, and
the classes of those two libraries are nominal, where a fixpoint is not its own
unfolding. `test_opening_a_fixpoint_is_opening_its_unfolding` in
`tests/test_laws.py` fails on it.

**A display text on `Regex`, so a failure names the pattern a caller wrote rather
than the one valgebra was given.** Refused. A translator writes a pattern in this
engine's dialect, and a failure names that text: valgebra-jsonschema writes
`^[a-f]{2}$` unanchored with its classes as code points. A marker's fields are its
identity, and a text beside the pattern fails either way it is read. In the
identity, one pattern under two texts is two constraints of one set, which a
refinement's deduplication keeps apart; out of it, deduplication keeps one, and
a failure names whichever text the build met first. The wording is the
translator's: valgebra-jsonschema's `Compiler.reworded` names a failure in the
schema's text. `test_a_regex_marker_holds_its_pattern_alone` in
`tests/test_pattern.py` fails on either reading.

### Arguments for the carrier change, and why each fails

| argument | why it fails |
|---|---|
| "the behavior already looks right" | a probe shows the walk, not the denotation |
| "the implementation already computes it" | `build_object` computes attribute checks into an `AttrRecord` it meets with the class's `Instance` atom; a computation on the way to that meet is not a set of its own |
| "it only changes which values a constructor sees" | subtyping is defined from the denotation, so that *is* the algebra |
| "the sources name no carrier, so adding one is free" | an absence of guidance is not permission. It also is not a refusal — the refusal rests on the admission test, not on this row |
| "a class carrier is unsound because `register()` mutates it" | false — class relations are re-decided on every call, never cached |
| "a downstream package needs it, and pays to route around it" | a consumer's requirement is a fact about the consumer. It is the loudest argument for growth and the weakest: every package built on valgebra will want the node that would make its own job easier |

Two rows need separating from the rest.

The `register()` row is an argument *against* the change, and it is also wrong,
so it is not a reason to refuse. The refusal rests on the admission test and the
two costs above, and on nothing else.

The downstream row is the one to watch, because it arrives with evidence
attached — a measured cost, a real user, a working reproduction — and none of
that bears on whether the set belongs in the algebra. **valgebra is not extended
to make a consumer's job easier.** A package that cannot express something with
the algebra as it stands has found a fact about itself; if the same limitation
also fails the admission test on its own terms, the test is what carries it, and
the consumer is at most the reason someone looked.

The asymmetry is the point: a consumer can always route around a missing node —
with a predicate, a conversion, its own translation — at a cost it measures and
accepts. The algebra cannot route around a node that should not have been added.

## Adding a variant

The compiler forces the exhaustive matches; the doc comment on `Schema` carries
the checklist of what it forces. Read it there rather than here: a second list
drifts by one entry and reads exactly like one that has not.

Two things the compiler does not force, and both are held by a test:

- **A representative in the node matrix.** `tests/test_node_matrix.py` reads the
  variants out of this file and fails when one carries no row, so a node cannot
  arrive without a case that exercises it.
- **A case in the denotation oracle.** `tests/test_denotation.py` pairs each
  generated schema with an independent Python predicate; a node it never draws is
  a node the oracle does not check.

## What the payloads address

Five payloads are integers addressing something the validator holds, and four of
them address the **same** constants pool: a literal's constant, a class, a
comparison operand, a user predicate. Each has its own type, and
[the type design page](type-design.md) owns why and what a crossing would cost.

`Constraint::MinLen`, `Constraint::MaxLen` and `Constraint::Regex` sit in the
same enum and are **not** pool indices at all — they carry the length or the
pattern inline. That is what the type says: a length or a pattern has no
remap, so the arms that must not move cannot.

## Composition, and the two moves

Two validators combine by interning the second's constants pool into the
first's and appending the second's definitions table. `Schema::reindexed` moves
the second schema's indices: a pool index to the slot the interning table gives
it, so a constant the first pool already holds -- by value for an exact `bool`,
`int`, `float`, `str` or `bytes`, by identity for anything else -- keeps the slot
it has there, and a definition index past the first table's length, by a
`DefShift`, a type of its own so the two moves cannot be transposed.

It is one walk: `Remap` carries both moves, and the walk asks each index space
how it moves. Two walks, one per space, would put every payload site in both,
and a site reached by one and missed by the other is a wrong index neither the
types nor an exhaustive `match` can see: the compiler forces an arm per variant
and cannot check that the arm moved anything. The
child set holds the other half of that argument. It is written in two places,
`mapped_children` for a walk that rebuilds (behind `Schema::map_children`) and
`push_children` for one that only reads, both exhaustive, so a walk that only
descends inherits the child set instead of restating it, and
`the_functor_and_the_traversal_describe_the_same_children` holds the two to one
set. The rebuild is a functor on the children:
`the_functor_keeps_the_identity_and_composition` holds it to adding nothing, over
every variant, and `a_rewrite_of_one_child_keeps_the_rest_of_its_node` holds a
rewrite that moves some of them to leaving the others. `remapped_where_moved`,
behind `Schema::remapped_by`, takes no wildcard on purpose: a future variant
carrying a pooled index must be a compile error there rather than a node that
silently keeps an index into the wrong pool.

The laws in `crates/valgebra-core/src/index_laws.rs` hold both entry points to
moving every payload by its own space's distance, counted through an enumeration
written in the test module rather than reached for in the IR — a check that
judges the walk against something other than itself.

## Recursion, and why the guardedness check answers what it does

`recursive` builds a fixpoint. The body is compiled with a `SelfRef` marker,
which `self_resolved` rewrites to a `Ref` into the definitions table before the
validator is returned — so no compiled schema holds a `SelfRef`. The rewrite
answers `None` for a subtree holding no marker of the fixpoint, as
`remapped_where_moved` does for one whose indices do not move: the paths to the
places the body names the fixpoint are rebuilt and the rest is shared, and
`recursive` reads whether the body names it at all off that answer rather than
comparing the body with its rewrite. A `SelfRef`
denotes no set, and a question asked inside the builder still meets one: the
walk stops on it (`unresolved_recursion`), which refuses the value from the
marker and from its complement alike and is no verdict, so every decider that
reads a walk declines there rather than reading the marker as the empty set.

A definition is admitted only when it is **contractive**: every occurrence of the
self-reference sits under a structural constructor.
`Schema::occurs_unguarded_under` decides that over the whole definitions table,
because an inner fixpoint that names this one puts the occurrence behind a `Ref`,
where a walk over the body alone sees a leaf. `recursive` in
`crates/valgebra-py/src/lib.rs` and a self-naming PEP 695 alias in `build.rs`
both run it on the resolved body. Its shape is worth stating because it is not
obvious from reading it.

**`Guarded::Yes` is absorbing.** The check is one rule over the child
traversal: each node joins its own guard onto the one it inherited
(`Guarded::join`) and asks its children under the result, and only a `Ref` met
under `Guarded::No` can answer true. `Schema::guards_children` is the one place
the structural constructors are named, in a match with no wildcard, so a new
variant is a compile error there; the algebraic combinators answer
`Guarded::No` and pass the guard through unchanged. Nothing below a structural
constructor is therefore ever reported unguarded, however deeply it nests.

Two properties in `crates/valgebra-core/src/laws.rs` pin that rather than
leaving it as a comment: the guard absorbs under every structural constructor
(`structural_constructors_absorb_the_guard`), and read from the top the check
agrees exactly with "the reference is reachable through algebraic combinators
alone" (`a_reference_under_only_combinators_is_unguarded`).

## Which laws construction settles

All of them: a schema is built in the lattice normal form. Members of a union or
a meet are flattened, ordered and deduplicated; the two identities are applied
(`A | nothing` is `A`, `A & anything` is `A`) and the two absorbing elements too;
`~~A` is `A`, `A | ~A` is the top, and `A & ~A` is the bottom -- read over the
flattened list, so a join holding every member of a union and that union's
complement is the top, and a meet holding every member of a meet and its
complement the bottom (`has_complementary_pair_within` in
`crates/valgebra-core/src/oracle.rs`). **Absorption is
not among them**: `A | (A & B)` and `A` are one set and two terms. Absorption is
one case of `A | B` folding to `A` wherever `A` contains `B`, and a containment
is what the decision procedures answer rather than what a constructor folds
([the decision page](decision.md) draws the line). A `recursive` whose body
never names the fixpoint is that body, `μt. A` being `A` where `t` does not occur
in `A`, rather than a definition no reference reaches. And the clause list
`open` and `close` rewrite names each key schema once, two clauses over one key
being one over the join of their values (`clauses_over` in `ir.rs`); the
constructor reads a clause list as written, and the frontend refuses a dict
display whose two keys build one key schema. `close` keeps that join only where
the list it writes closes to itself: the top clause reads as the region whatever
it was joined from, so a list whose keys a clause claims all of stands as written.

The three complement laws differ from the rest in what they need. `~~A` holds of
anything, because a complement is evaluated by negating what is under it, so
negating twice asks the same question once -- even of an atom that answers by
running code. The other two ask `A` *twice*, and a predicate or a class with an
`isinstance` hook may answer differently each time; those two folds are asked of
the atom first (`denotes_a_set_within` in `crates/valgebra-core/src/oracle.rs`),
and decline for one not known to be a set. Construction asks with no bindings in
hand -- `Schema::union_within` and `Schema::meet_within` pass `NoLeafRelations`
-- and only the bindings hold a class object, so the two folds decline for
**every** `Instance`, a plain class included: `intersection(C, complement(C))`
stays a meet of the pair, and `is_empty()` decides it empty. The law holds of the
set a plain class denotes; only the fold declines, and the decision procedures,
which do ask the bindings, answer it. `open` and `close` read that pair as every
key without asking (`keys_joined` and `key_read` in `ir.rs`): it is every key over
an atom answering one way for a key, and an atom answering two ways gives the list
no set for a rewrite to move, so a class rewrites as a kind does.

**A record's fields are ordered by name**, as `str` orders two names, so two
spellings of one record are one term. `canonical_fields` in `ir.rs` compares
the names a byte at a time rather than handing each comparison to `memcmp`: a
field name is a few bytes, and the call costs more than reading them does.
`field_names_are_ordered_as_str_orders_them` in
`crates/valgebra-core/src/schema_tests.rs` holds the two orders to one.

**Deduplication is `A & A = A` and `A | A = A` for every member, a predicate
included.** Two equal members are one term, so `intersection(P, P)` is `P`, and
`Annotated[int, f, f]` holds `f` once and calls it once a value. It asks no
member whether it is a set, as the two complement folds do, though it changes
how often a predicate runs: one that does not answer from its value alone may
answer `P & P` and `P` apart, and construction reads the spelling as the one
call. That is the cost of `==` being equality of a normal form, below.

**Why the normal form rather than a free term.** A constructor that folds some
laws and not others is neither: it renders `union(int, int)` as `int | int`,
unequal to `int`, while `union(int, complement(int))` renders `anything`, so `==`
is equality of nothing in particular and `repr` shows a shape no rule was written
for. Normalizing at construction makes `==` equality of a normal form -- which is
what the API reference calls it -- and makes the shape every rule downstream may
assume the shape it gets. The form is one per
spelling, not one per set: two spellings of one set can still compare unequal,
and the set question is `is_equivalent`.

The code that decides it is `crates/valgebra-py/src/equality.rs`, which reads
two validators through their constant pools rather than slot for slot: a pool
index means nothing outside the validator holding it, so two schemas spelled
alike from different pools compare equal only if what the indices *name* is
equal. A definition index is read the same way: a reference is compared through
the definition it names, and the two tables' definitions are paired one to one
as the comparison meets them, so two tables numbering one set of definitions in
two orders hold one schema -- equality up to a renaming of the binders, the
equality any term language with binders has. Composing two validators places
the second's definitions by the same pairing (`place_definitions` in
`crates/valgebra-py/src/build.rs`), so a definition the first already holds is
that definition rather than a copy the folds would read as another term. It is one of the binding's swept surfaces, and it decides `==` and
nothing else -- `is_equivalent` is the decision procedure, a different question
with a different answer, and [the algebra page](../guides/algebra.md) is about why.
A union's or a meet's members, a map's clauses and a refinement's constraints
are matched as the sets they are. Members are matched in place up to the first
one out of place, and each after it among the other side's members that hash
alike, so two validators built alike compare in one pass and two spellings of a
wide `Literal` in one comparison a member; a map's clauses and a refinement's
constraints by a search from the front, and
`the_search_asks_what_a_search_from_the_front_asks` holds the bucketed search
to it. The digest `__hash__` reads is kept on the
validator once computed.

**Both sides or neither.** A law folded in `union` and left standing in
`intersection` is two answers to one question, so such constructors would
disagree with each other. Stating a law once, in the place a schema is built, is what lets a rule downstream assume
no such shape reaches it.

That assumption is why a transform that *descends* must refold. Opening the
records in `{a: int} | ~{a: int}` maps both sides to one schema beside its own
complement: a shape construction promises never survives it, so
`records_opened` refolds what it rebuilt. The other rewrites neither flatten
nor fold. Reindexing, resolving a self-reference and renumbering definitions
relabel a pool slot or a reference, and what a relabeling can move is order:
a member list, a refinement's constraints and a map's clauses are sets sorted
by a key that reads the slot, so each is sorted and deduplicated again where it
is rebuilt. Sorting is all a relabeling needs, because interning is one-to-one
-- a pool holds one slot per constant -- so two members are equal after it
exactly when they were before, and no complement law gains a pair to fold.
`a_renumbered_set_is_canonical` in `crates/valgebra-core/src/index_laws.rs`
holds the order. The order is written by hand (`impl Ord for Schema` in `ir.rs`):
what asks a predicate of the value after what asks none, which puts a caller's
code last in a union and a meet
([What runs a predicate is asked last](walk.md#what-runs-a-predicate-is-asked-last)), then
the variant's place in the declaration and then each payload, as a derived one
gives, with two handles of one node equal before either is read. A shared child
read as a tree is the product of its sharings, so without that step a sort
compares an unfolded body against itself node by node;
`the_order_on_schemas_is_total_and_agrees_with_equality` in `laws.rs` holds it
to equality. Unfolding a reference does change the shape -- a definition's
union can land inside a union -- and its one reader is the lowering to the set
representation, which takes a shape as it comes. An unfolding builds one body
for each definition, unfoldings left and polarity, every reference holding that
handle (`Schema::unfolded`).

The cost is that `repr`, `==` and the reported error follow the schema as
*built*, not as written: `intersection(int, complement(int))` is `nothing` and
reports `no_match`. That is recorded in
[the error model page](../guides/error-model.md), where a reader meets it.

## What a length is

`MinLen` and `MaxLen` read the number of items a builtin container **holds** --
a `str`, `bytes`, `list`, `tuple`, `set`, `frozenset` or `dict`, a subclass
included -- and `len(value)` for any other value (`Constraint::MinLen` in
`ir.rs`, `stored_len` in `crates/valgebra-py/src/check/walk/scalar.rs`).

The rule exists because a value must have *one* length. A sequence schema walks
the storage a `list` or `tuple` holds, so `[int, int]` counts elements, while a
length marker calls `__len__`, which a subclass may override to say anything. A
value with two lengths belongs to `Annotated[list[int], MinLen(5)]` and not to
the five-element shape, though both were written to mean the same narrowing —
and a set whose membership depends on which half of a schema asks is not a set.
Reading the storage in both places is what makes `MinLen(1)` on `list[T]` the
same set as a one-element prefix, which is what lets the algebra hold sequence
lengths structurally at all.

The choice is between *what the value reports* and *what the walk can see*, and
only the second is available to both halves. `__len__` answers only for a value
with no builtin container behind it, which has no storage to read past it: the
rule is not "distrust `__len__`", it is "one length, and it is the one the walk
reads for that kind".

## What `Any` is

`typing.Any` is the top, spelled. The decision layer reads it as `Anything`;
the term keeps the spelling so that `repr` can give it back.

A runtime validator asks one question of a schema — does this value belong —
and to that question `Any` answers yes for every value. The walk says so, with
one arm for both. Gradual typing (Siek & Taha)
holds the dynamic type apart from the top for a *second* question, consistency,
which a static checker asks at every site where a value crosses between typed
and untyped code. A validator has no such site and never asks it. Keeping the
atom for a question nobody asks costs a decision that disagrees with the walk:
`complement(Any)` admits nothing at runtime, so `intersection(Any,
complement(Any))` is the empty set, and an `is_empty` that declines to say so
is not conservative about a set — it is describing a set the library does not
check against.

So `Any` is not a variant. Building it yields `Anything` carrying a
`Spelling`; `render` reads it and writes `Any`; every relation and every law
reads the top. The flag is a term fact like a field name, and it is not a set:
two schemas that differ only in it are equal. That is not a rule asking to be
followed — `Spelling` implements `PartialEq`, `Ord` and `Hash` by hand so every
spelling compares and hashes alike, and a rule that tried to branch on it would
find two values it cannot tell apart. Two things read it by matching the
variant, and no relation or law may: `render` in the bindings, which writes it
back, and the sharing table in `ir/intern.rs`, which hashes and compares it so
that it never hands a caller back the spelling it did not write. What is lost is
the ability to say "this branch was deliberately not checked" *inside the
algebra*; what is kept is that the reader sees it in `repr`, which is where they
looked for it.


## What a `TypedDict` denotes

A `TypedDict` class denotes the set its typing spec assigns to it: an **open**
record, unless the class says `closed=True` or gives `extra_items` (PEP 728, in
the spec). The dict-literal form `{"a": int}` stays **closed**.

The reason is who wrote the spelling. `Validator(TD)` reads an annotation whose
meaning is fixed elsewhere, and reading it as a different set — closed, when the
spec says open — is a deviation a caller has no way to see: the class carries
no mark of it. The dict-literal form is this library's own, and a schema written
as a *shape* means that shape. A user who wants an open shape writes the
open marker; a user who wants a closed `TypedDict` writes `closed=True`. Both
sets are spellable both ways, so the choice fixes defaults only, and each
default is the one its author's spec gives.

`ReadOnly` is stripped: it constrains writers, and a value has no writers.
`total`, `Required` and `NotRequired` set key optionality. The open reading is
one clause admitting any value at every `str` key the class does not name, so
`{"name": "Ada", "note": "x"}` is a member of one declaring only `name`.

## Where a class and an attribute record go

A value's class, and the attributes it must carry, narrow a value **within its
kind**; they are not a kind. The descriptor therefore holds them as lines of
the kind's component: each component is a small union of lines
`structure ∧ classes ∧ attrs`, complemented as a DNF inside the kind, and a
class beside a builtin kind is one more line of that kind.

The two other shapes fail one test each. A DNF over the whole
descriptor loses the kind partition — every operation becomes a DNF operation
over every kind, and the cheap disjointness across kinds, which is most of what
the partition buys, goes with it. Scoping classes to the `other` kind fails the value it was built for: a dataclass
that subclasses `int` has an integer kind and a class, and a component that
cannot hold both is one that cannot decide it. Per-kind lines keep the
partition, split a line's complement into two lines -- the structure's
complement, and the kind met with the objects' complement -- and are the
shape the record atom already has, so the code exists once.

Its one precondition holds: guards are held by handle, so a component may be a
union without multiplying the memory of every automaton that carries one.

What is *not* a precondition is the descriptor replacing the decision
procedure. That caution is about **consulting** a DNF descriptor
beside a procedure that already answers — paying twice for one verdict — and it
is why no reading asks the descriptor where the rules have decided. It says
nothing about building the representation, which is asked where the rules
decline and is checked against membership over generated values like every other
part of the descriptor.

Lowering an `Instance` needs the bindings to say which classes a class derives
from, and the object pool answers it: three questions in all -- what an operand
is, what a literal names, and what order a class carries. See "How a class reaches the core" below.

## What a class with attributes is, on the surface

An object schema is the meet of an instance atom and what the class declares --
an attribute record where the fields are named, a tuple shape where they are a
`NamedTuple`'s positions -- and the surface does not change:
`repr(Validator(Pt))` stays `Pt`, and a value that is not an instance reports one
violation, `instance_type`.

The meet is right in the algebra — it is what the attribute form *is* — and
left alone it would change two things a user sees: `render` would write it as
`intersection(Pt, object(x=int))`, and the walk's explain mode, which collects
every failed member of a meet, would add attribute violations about a value that
is not an instance. Neither is information: the first is the algebra's spelling
of a thing the user spelled as `Pt`, and the second reports attributes of an
object that has no reason to have them.

So the surface is preserved by construction. `Schema::object_class` recognizes
the pair — exactly one instance atom beside exactly one declaration, an
attribute record or a sequence, other members tolerated — and `render` and a
union's branch label both read the class out of it, which is why the shape is
recognized once rather than matched at each of them. The shape is not the
class's declaration on its own evidence: a class with no fields met with
`list[int]` or with a protocol's record has it, as has `instance_of(C)` met with
a record `C` does not declare, and the schema does not record which class
declared a member. So each reader asks the class. The label asks whether the
class declares a member of that kind, a dataclass a record and a named tuple a
tuple, and otherwise names the meet's members; `render` asks that and then
whether the class's name builds the pair, compared as `==` compares two
validators, and otherwise prints the meet whole, so a repr never names a class
where its name reads back as a larger set. The label stops at the kind because
it is computed on every refused union and names a record by its kind alone. The walk stops collecting
once a member of a meet has failed *at the meet's own path*: a member that
rejects the value itself has settled it, and a member that fails inside the
value leaves the others meaningful. That second rule is not specific to classes
— it is the one a refinement already applies between a base and its constraints,
which is why `Annotated[int, Gt(0)]` does not report a bound on a string — and
it is recorded in [the error model page](../guides/error-model.md). The error snapshot
pins both.

## How a class reaches the core

The core holds no Python objects, so a schema names each one by an index into the
validator's table and the lowering asks the bindings to read it. `Constants` is
that question, in three parts: what a comparison operand is, what a literal
names, and -- since a class is a set the descriptor holds -- what order a class
carries.

A class answers as a snapshot, `Class` in
`crates/valgebra-core/src/descr/classes.rs`: an id, the ids of the classes its
`__mro__` lists, a layout tag, the kind that layout confines an instance to, and
what a direct instance can carry (`Attributes`).
The snapshot is taken once, at lowering, rather than by asking `issubclass`
again later, because `abc.ABC.register` rewrites the subclass
relation after a schema is built and a relation that moves is not an order to
reason in. A class whose metaclass answers `isinstance` or `issubclass` itself is
declined outright, on the test the decision procedure already applied: two
occurrences of one such class can disagree, so `A ∧ ¬A` is not empty and the law
that says it is must not fire.

The layout tag is how disjointness is *proved* rather than guessed, and
`layout_of` in `crates/valgebra-py/src/oracle.rs` reads it. Python refuses a
class deriving from two others unless the layout one lays down extends the
other's: `class C(int, str)` is "multiple bases have instance lay-out conflict",
and so is `class C(A, B)` for two classes whose own `__slots__` each add a slot
over `object`. A type defined in C lays down a layout where its instance is
larger than its base's, which is the test CPython's `solid_base` puts to a
static type. The flags, the base and the sizes are the ones Python set on the
type object, read through `type`'s own descriptors, which a metaclass does not
answer for. `complex` lays one down, and `Exception`, holding what
`BaseException` lays down, carries that one, so `class C(ValueError, TypeError)`
builds. So two classes whose layouts neither extends -- two builtins, `complex`
and `int`, or two classes laying down slots of their own -- share no value, and
no class can derive from both. PyPy refuses the same classes and names no size,
so there a type defined in C is read by its slots alone. A class that lays down no layout -- built on no builtin, and
adding no slot -- takes the plain tag, which conflicts with nothing:
`class Both(Plain, MyStr)` builds, so a plain class and a `str` subclass do
share values. Everything else is undecided, which is the honest answer -- two
unrelated classes may still meet in a subclass nobody has written yet.

An operand is read by its **exact** type. A subclass of `int` carries its own
`__eq__` and its own `__hash__`, and the sets the descriptor holds are Python's
equality on the builtin scalars alone, so a subclass instance is a value the pool
declines rather than one it kinds wrongly. Declining refuses the lowering, which
leaves the schema to the decision procedure; kinding it wrongly would put a value
in a set it is not in.

## What it costs to build a descriptor

`a ≤ b` is `a ∧ ¬b = ∅`, and the descriptor answers that question for schemas the
decision procedure declines. Whether it may be *asked* is a cost question, and
the cost is measured on the shapes the two disagree about.

The wins are cheap and the costs are exponential in nesting depth, both measured
by `cargo bench --bench core`; [the decision page](decision.md) names the rows
and what they say. Bounding the depth does not bound the cost, because breadth
multiplies too: a union of four records at depth three, minus a union of its
siblings, spends **345
milliseconds** and then *refuses*, because the result exceeded the line bound.

A question about a base is **read** rather than built. Lowering a refinement
asks whether the base lies within a handful of kinds, and the components answer
that one at a time and in place; constructing the complement of a union of those
kinds and meeting the base with it gives a descriptor whose only use is to be
tested for emptiness, and it costs two thirds of the relation matrix; reading
the question in place is what the instruction gate's `--decision-matrix` shape
holds, with every checksum unchanged.

That last number is the shape of the problem. `MAX_LINES`, `MAX_ATOMS` and
`MAX_STATES` -- rows in the table of every bound in the tree
([the architecture page](architecture.md)) -- bound the descriptor a build may
**produce**, and say nothing about the work a build may **do**. Held by them
alone, refusing costs as much as succeeding, and a caller cannot buy safety by
being asked to accept less: the cost is not a bound set too high, but a quantity
those bounds do not measure.

So the decision is:

**The descriptor may be asked only under a budget on the work a build does, and
a build that would exceed it refuses before spending it.** The budget is spent
where the recursion is -- the three closure operations, and a guard's own meet,
join and complement -- so a build that is about to be expensive stops while it is
still cheap. Outside a build there is no budget and nothing is charged, which is
what leaves the laws and the tests measuring the algebra rather than the meter.

Two things follow, and they are the reason this is recorded rather than assumed.
The descriptor **does not replace the decision procedure**. A schema whose build
runs out of budget still has to be decided, as does a recursive one, which no
finite descriptor holds. And the descriptor is asked **after** the rules, not
before: it can only turn "not proved" into "proved", so both orders give the same
answers, and building a descriptor beside a verdict the rules already reached is
work whose result is discarded.

There is a second bound, and the allowance does not replace it. An allowance
bounds what a build spends once it has started; it cannot bound what starting
costs. A lowering builds an automaton at every sequence node and a powerset at
every set node, and none of that is a product to charge for, so a build held to
`WORK` and nothing else still pays that floor before the allowance can stop it --
on the shapes a relation is asked about, far more than the structural rules spend
answering the whole question. The `DEPTH` doc comment in
`crates/valgebra-core/src/descr/lower.rs` carries the measurement.

So a build that will not pay for itself is refused *before* it is walked, and
**nesting** is what says which. Depth is the exponential, which the
`lower_nested_records_depth*` rows of `cargo bench --bench core` show, run under
`Bounds::UNHELD`; breadth is not, and `BUDGET` holds it instead. Every relation
the descriptor decides and the rules do not nests five deep or less, which is
where `DEPTH` sits; the shapes that blow up nest ten and deeper. Bounded at
`DEPTH`, the whole widening costs the decision path a fraction the
instruction-count gate holds, and the validation path, which no relation is on,
is unchanged.

What it does cost is the fuzzer. Every input the rules decline builds two
descriptors, so the decision target executes far fewer inputs a second than a
target asking the rules alone would, over more covered features and more
resident memory. That is a testing-capability cost rather than a user-facing
one, and the route out of it is a target that asks the rules directly for the
high-volume properties, with the descriptor on a target of its own. Until there
is one, the nightly run buys the reach back with time: each target's budget is
`nightly-libfuzzer`'s in `.github/workflows/ci.yml`, because the throughput is
CPU-bound and nothing else moves it.

## What a bare builtin class denotes

`list` and `list[object]` admit exactly the same values: every list, a subclass
instance included. Read as two sorts of thing they are undecidable against each
other -- `list[object]` is a sequence node in the `List` kind, and an
`isinstance` atom sits in no kind at all, so the two never meet on a line.

**A bare builtin container is its kind.** The frontend maps `list`, `tuple`,
`set`, `frozenset` and `dict` to the kind's own top -- `list[anything]`,
`tuple[anything, ...]`, `set[anything]`, `frozenset[anything]`,
`dict[anything, anything]` -- which is the set the typing spec assigns an
unparameterized generic, and the set the walk already checked. The two spellings
build one schema and compare as one. `str`, `bytes`, `int`, `float` and `bool`
are their kinds too; this is the rest of that rule.

**A class laying down a builtin layout goes on that kind's line.** Every
instance of a `str` subclass is a `str`, so the class constrains a value *within*
the `Str` kind rather than instead of it, and putting it there is exact: it is
where `MyInt ≤ int` and `MyStr ≤ str` are decided. The layout is what says which
kind, and it is the layout the class lays down rather than the one it inherits,
because a subclass keeps it.

**A class laying down no layout of its own goes on every kind, and must.**
`class Both(Plain, MyStr)` builds and its instances are strings, so a plain
class's instances are not confined to the kindless slot -- a subclass may add any
layout. Placing such a class narrowly would be the one direction that is unsound:
claiming a value does not exist. It stays on every line.

**A class laying down a layout that is no builtin's goes on the kindless slot
alone.** Its own `__slots__` over `object`, or the instance a type defined in C
such as `complex` adds to `object`, lay down a layout no subclass can combine
with a builtin's, so none of its instances is ever of a listed kind.
`Descr::instance_of` in `crates/valgebra-core/src/descr/mod.rs` places all three.

## Which representation decides

Two decide, and the order between them is a cost measurement rather than a
preference.

The **descriptor** asks the question literally: a schema denotes a set, `a ≤ b`
is `a ∧ ¬b = ∅`, and each kind carries a representation closed under the three
operations. Everything it can build, it decides, and it builds no cycle, no
predicate and no class whose metaclass answers `isinstance`.

The **structural rules** decide by shape, and reach what the descriptor cannot
build: every recursive schema is theirs alone. Where both reach, building a
descriptor costs about two orders of magnitude more than a rule that already
answers, which [the decision page](decision.md) measures under "The bounds,
each measured"; a shape the rules settle in nanoseconds is not worth a set
representation. So the rules answer first, and the descriptor answers where
they decline.

What that ordering is *not* is a second opinion. Both are asked of the same
question, both answer in the same three values, and both are sound, so where
both decide they agree: neither overturns the other, and neither is asked once
the other has decided. Nor is one an optimization of the other. They are two
sound deciders with partly disjoint reach, joined where the rules decline and
held to each other by `tests/test_completeness_probe.py`, and the page that
describes the decision says so in that order.

**A rule earns its place by answering a shape the descriptor refuses, or by
answering a common one far more cheaply.** A rule that only repeats what the
descriptor decides is dead weight the mutation sweep cannot see through the
public relations, and it goes. Each rule that stays is named on
[the decision page](decision.md) with which of the two reasons it has.

**Every bound is measured.** A numeric bound in the decision -- the nodes a
lowering reads, the nesting it descends, the work a build spends, the steps the
rules take -- is admitted only with a workload in the tree that reproduces the
number it was set from. A bound whose number lives only in a comment cannot be
re-derived on another machine, and cannot fail when the shape it guards against
changes. The three a lowering can run out of are named together as `Bounds`, and
`crates/valgebra-core/benches/core.rs` measures each against the shapes it was
set from, with
`Bounds::UNHELD` to show what a build costs without them.

That measurement also says where the cost is not. A descriptor does not
allocate a component per kind to fill one: an empty component is an empty
`Vec`, which allocates nothing, and a whole `Descr` is twelve `Lines` -- one per
kind and the kindless slot -- moved by value. The cost is in the products, which
is what the three bounds hold.

## Which whole-schema operations stay

`open`, `close` and `ensure` stay; a method that reduces a schema is refused
above.

The test is the one this page states for a node, applied to a method: a method is
justified by what neither typing nor the algebra can express. `open` and `close`
rewrite **every record a schema declares, at any depth, inside its recursive
definitions** -- the sets they produce are spellable one at a time
(`{"a": int, anything: anything}`), and the traversal is not. They are the
whole-schema operations the contract admits. Both are term rewrites, declared
as such: two spellings of one set can open into two, and close into two -- a
meet of two open records and the open record of their fields are one set, and
closing them gives an empty meet and a record. What the laws hold is that
closing commutes with absorption and that a second application gives the set
the first did ([the theory page](theory.md)).

Neither is defined inside a `recursive` builder. The rewrite reaches a
fixpoint's records through the reference to its definition, and the placeholder
a builder holds names a definition not built yet. Read as a term declaring no
record, the placeholder would come out of the rewrite as it went in, and
`recursive(lambda t: union(None, {"k": Validator(t).open()}))` would be the
fixpoint built without `.open()`, which refuses `{"k": {"k": None, "z": 1}}`
where its body written out around it admits that value. So both ask
`Schema::holds_a_self_ref` of the root and of every definition first, and refuse
a schema holding one (`refuse_a_placeholder` in
`crates/valgebra-py/src/validator.rs`). The refusal is wider than the failures:
a body whose opened part reaches no record outside the call would keep its
unfolding, and no rewrite can tell it apart before the builder returns. Each set
it refuses is written another way, by opening the validator `recursive` returns
or by writing `anything: anything` where a record is declared.

`ensure` is `validate(x); return x` and is kept for what it reads as, typed as
the identity it is. That is a judgment about the surface rather than about the
algebra, and it is the only one here.

**And the operator surface stops at `|`.** It is there because Python's own type
syntax writes a union that way -- `int | str` is a union before this library
sees it, and `__ror__` is what lets `None | validator` work -- so answering `|`
is answering the language. `&` and `~` would be second spellings of
`intersection` and `complement`, which
[the ship-versus-recipe rule](architecture.md#where-new-work-goes) refuses: shorter is not a
reason. `in` is kept for the reason `|` is: it is Python's own
spelling of the one question the product answers, membership, as `|` is
Python's spelling of a union, where `&` and `~` would spell combinators the
language has no operator for. A validator does not pickle either, and the
refusal says what to send instead ([the boundaries page](../explanation/boundaries.md)).

## The limit

The IR is a tree of shared handles with back edges, interned per thread by
`ir/intern.rs` rather than held in an arena of ids. A
node's child is a shared pointer and the lists it holds -- a join's members, a
record's fields, a map's clauses, a refinement's constraints -- are shared
slices, so *carrying* a subtree costs a reference count rather than a copy of
everything under it: passing a schema into a union, holding it on a trail,
returning it from a transform, and reading it from two validators at once are
all cheap.

What sharing gives beyond the copy is identity where a node is built twice:
`ir/intern.rs` hands back one handle, which is the key a memo over goals would
need. What is missing is the memo itself, and the reason is the trail a
coinductive decision carries rather than a missing key — a result reached under
an open hypothesis may not be kept once the hypothesis is discharged. The rules
carry a work budget instead ([the decision page](decision.md)).

A transform over the tree answers with the handle it was given when it changed
nothing: opening a schema with no record in it, closing one already closed, or
rebuilding one side of a composition whose indices do not move all return the
input rather than a copy of it. `with_records_open_depth32` in
`cargo bench --bench core` is the shape that reads it.

The trade the shared representation makes is visible in the gates. Carrying a
subtree is cheap and the node is small -- `ir.rs` pins its size, so a layout
change is a compile error -- which the membership walk and the decision
procedures both read; *building* one is dearer, because a list is copied into
the node's slice rather than moved into it, and a pass that rebuilds every node
in a tree pays that on each. Both directions are budgeted in
`scripts/perf_budget.json`, so neither is a claim.

What that costs is bounded by what the rules are for. They are the fast path
rather than the whole answer: a shape they run out of budget on is asked again of the sets it
denotes, and the descriptor interns the guard behind each object line, so sharing
exists where a set is built as well as in the tree.

The limit that remains is the one no memo reaches. A cycle has no finite set
representation here, so a recursive schema is decided by the rules or not at
all, and that fragment -- not the missing memo -- is what stands between this
procedure and a complete one.
