# The theory

What the design rests on, and which code each result touches. A citation here is
a claim that a specific line exists because of it, not a reading list.

Each entry is tagged **LOAD-BEARING** (code here rests on it), **GUIDING**
(shapes a decision without being an algorithm), or **PLANNED** (on the path, not
built). A planned reference is an intention; it never implies the thing is built.
Three more tags carry what the results *demand* rather than what they say:
**OBLIGATION**, a shape the implementation must have for a result to do any
work; **DEVIATION**, a point where the tree departs from its source on purpose
and names the cost; and **NOT-REACHED**, a thing this tree does not do, given
only where a test fails on the day it starts doing it.

Every paragraph tagged LOAD-BEARING, OBLIGATION, DEVIATION or NOT-REACHED is
followed by a `HELD-BY:` line naming the tests that fail when the sentence is
false, or an `OWED:` line naming the tests it is owed and why they do not exist
yet; a GUIDING or PLANNED tag carries an id and no holding line. A claim the code
implements also gives an `IMPLEMENTED-BY:` line naming the items that implement
it, as [citing a paper](writing.md#citing-a-paper) says.
`tests/test_theory_ledger.py` holds both directions: a claim with neither line
fails, a name that resolves to
no test fails, an owed name that already resolves to one fails, and the count of
`OWED:` lines is recorded there and may only fall.

A paragraph restating the project's own argument -- the working notes the
distribution does not carry -- also gives a `SOURCE:` line: the numbered section
it comes from, and the sentence quoted. That line is what keeps the argument
from being a second ledger. It is held in both directions too: a citation into a
section that is gone, or a quotation the section no longer contains, fails; and
a result the argument tags that no paragraph here restates fails, so a claim
cannot be argued there and left with no tag, no `HELD-BY:` line and no test.
Both stand down where the notes are not in the clone, which is every clone but
the author's, so the reading is done where it can be done.

Some of this is decades old and stays, because a theorem does not expire.
Stone's representation theorem and Nakano's guardedness modality are exactly the
results the design leans on, not dated approximations of them.

## Works cited by label

A citation names a work by its label and the place in it: `[Cas23, (22)]` is
the equation tagged (22) in the work labeled `Cas23`, and `[FCB08, Lem. 6.5]`
is the lemma numbered 6.5 in `FCB08`. A label is the one the `alpha`
bibliography style builds from the authors and the year, which is how these
works label one another, and this table is the one place a work's identifier
is written. A number is the one the copy in the third column prints; a
preprint and the published version can number a result apart.
[Citing a paper](writing.md#citing-a-paper) says when to cite and where.

| Label | Work | Owns here | Read in | Identifier |
|---|---|---|---|---|
| `ABC+22` | Attouche, Baazizi, Colazzo, Ghelli, Sartiani & Scherzinger, "Witness Generation for JSON Schema", *PVLDB* 15(13), 2022 | a value outside a schema built by pushing its negation through each operator | the published article | [doi:10.14778/3565838.3565852](https://doi.org/10.14778/3565838.3565852) |
| `ABC+26` | Attouche, Baazizi, Colazzo, Ghelli, Sartiani & Scherzinger, "Witness Generation for Classical JSON Schema", *TODS* 51(4), Article 22, 2026 | a number outside a list of others, found among one candidate more than the list holds | the published article | [doi:10.1145/3799416](https://doi.org/10.1145/3799416) |
| `AC93` | Amadio & Cardelli, "Subtyping Recursive Types", *TOPLAS* 15(4), 1993 | the trail of recursive subtyping, the unfolding of a reference, the least system of equations a schema is | the published article | [doi:10.1145/155183.155231](https://doi.org/10.1145/155183.155231) |
| `Alu21` | Aluffi, *Algebra: Notes from the Underground*, Cambridge University Press, 2021 | the integers: a residue and a quotient, the common multiples, a congruence solved; and what an equality must join for a question to be one of its classes | the published book | [doi:10.1017/9781108955911](https://doi.org/10.1017/9781108955911) |
| `BBC+26` | Baazizi, Ben Ali, Colazzo, Ghelli, Klessinger, Sartiani & Scherzinger, "JSON Schema Inclusion through Refutational Normalization" | the rules of a structural inclusion: the uninhabited subject, the unions on either side, the arrays | the preprint, v4 of 10 August 2026 | [arXiv:2603.25306v4](https://arxiv.org/abs/2603.25306v4) |
| `BGHL11` | Bierman, Gordon, Hriţcu & Langworthy, "Semantic Subtyping with an SMT Solver" | a predicate asked at a value: the tests whose answer there is the set's | the report MSR-TR-2010-99, revised December 2011, of the *JFP* 22(1) paper | [doi:10.1017/S0956796812000032](https://doi.org/10.1017/S0956796812000032) |
| `BH98` | Brandt & Henglein, "Coinductive Axiomatization of Recursive Type Equality and Subtyping", *Fundamenta Informaticae* 33(4), 1998 | inclusion between recursive types as the greatest fixpoint of its rules, and assuming the goal as its proof principle | the authors' version | [doi:10.3233/FI-1998-33401](https://doi.org/10.3233/FI-1998-33401) |
| `Cas23` | Castagna, "Typing Records, Maps, and Structs", *PACMPL* 7(ICFP), Article 196, 2023 | records and maps: the atoms, their operations, the backtrack-free rules | the published article, with its appendices | [doi:10.1145/3607838](https://doi.org/10.1145/3607838) |
| `Cas24` | Castagna, "Programming with Union, Intersection, and Negation Types", *The French School of Programming*, Springer, 2024, pp. 309-378 | subtyping as inclusion, the membership predicate, a union of products with one component in common | the preprint, v4 of 27 March 2024 (arXiv:2111.03354v4) | [doi:10.1007/978-3-031-34518-0_12](https://doi.org/10.1007/978-3-031-34518-0_12) |
| `CD24` | Castagna & Duboc, "Guard Analysis and Safe Erasure Gradual Typing: a Type System for Elixir" | a descriptor per kind of atom, tuples as unions of atoms, the gradual pair, a type's two materializations | the preprint, v4 of 2 June 2026 | [arXiv:2408.14345v4](https://arxiv.org/abs/2408.14345v4) |
| `CX11` | Castagna & Xu, "Set-theoretic Foundation of Parametric Polymorphism and Subtyping", ICFP 2011 | a predicate as a type variable: a relation under every assignment of sets | the published paper | [doi:10.1145/2034773.2034788](https://doi.org/10.1145/2034773.2034788) |
| `DV14` | D'Antoni & Veanes, "Minimization of Symbolic Automata", POPL 2014 | the word and sequence automata: guards, minimality, partition refinement | the published paper | [doi:10.1145/2535838.2535849](https://doi.org/10.1145/2535838.2535849) |
| `FCB08` | Frisch, Castagna & Benzaken, "Semantic Subtyping: Dealing Set-Theoretically with Function, Union, Intersection, and Negation Types", *JACM* 55(4), 2008 | the model: interpretation, normal forms, kinds, products, simulations | the published article | [doi:10.1145/1391289.1391293](https://doi.org/10.1145/1391289.1391293) |
| `HSHP20` | Habib, Shinnar, Hirzel & Pradel, "Type Safety with JSON Subschema" | a step entailed by a step it divides, a number's bounds rounded to its multiples, and two arrays related at every index | the preprint, v2, of the ISSTA 2021 paper | [arXiv:1911.12651v2](https://arxiv.org/abs/1911.12651v2) |
| `HVP05` | Hosoya, Vouillon & Pierce, "Regular Expression Types for XML", *TOPLAS* 27(1), 2005 | sequences as regular expression types, the classical algorithm, hash consing | the published article | [doi:10.1145/1053468.1053470](https://doi.org/10.1145/1053468.1053470) |
| `JV20` | Jhala & Vazou, "Refinement Types: A Tutorial" | refined base types and their subtyping | the preprint, v1 | [arXiv:2010.07763v1](https://arxiv.org/abs/2010.07763v1) |
| `LN26` | Laurent & Nguyễn, "Implementing Set-Theoretic Types", *PACMPL* 10(OOPSLA2), Article 334, 2026 | a node met during its own traversal read as empty, the assignment a type's emptiness turns on, a type printed as named nodes | the HAL copy, hal-05369012 | [doi:10.1145/3839466](https://doi.org/10.1145/3839466) |
| `Nak00` | Nakano, "A Modality for Recursion", LICS 2000 | guardedness: the variable of a recursive type under a guard | the published paper | [doi:10.1109/LICS.2000.855774](https://doi.org/10.1109/LICS.2000.855774) |
| `New26` | Newton, "Type-Theoretic Habitation Checks in Symbolic Finite Automata under Three-Valued Subtyping" | a symbolic automaton whose guards may be open: the three answers of its emptiness, the two walks that read them | the preprint, v1 of 9 December 2026 | [arXiv:2612.15072v1](https://arxiv.org/abs/2612.15072v1) |
| `To09` | To, "Unary Finite Automata vs. Arithmetic Progressions", *Information Processing Letters* 109(17), 2009 | a word of a length: the cycle a long path through an automaton passes, and less which it is a path still | the preprint, v1 | [doi:10.1016/j.ipl.2009.06.005](https://doi.org/10.1016/j.ipl.2009.06.005) |

## The frame: a schema denotes a set

**Scott and Strachey, denotational semantics.** A schema's meaning is the set of
values it admits; validation is membership in that set; subtyping is subset
inclusion. **[LOAD-BEARING: denotational-semantics]** — every variant's doc comment in
`crates/valgebra-core/src/ir.rs` states a set, and
[the schema IR page](schema-ir.md) is that frame written out.

HELD-BY: test_walk_matches_denotation, test_node_admits_its_denotation

The consequence worth naming: because subtyping is inclusion and Python makes
`bool` a subclass of `int`, `bool` is a **subtype** of `int` rather than disjoint
from it. That is not a valgebra choice; it follows from the frame plus a fact
about Python.

## The algebra: a Boolean lattice of value sets

**Union, intersection and complement over value sets form a Boolean algebra**,
and the folds the constructors apply are its laws. A set-theoretic
interpretation takes a union to the union of the sets, a negation to the
complement and the empty type to the empty set [FCB08, Def. 4.1], so every law
of the algebra of sets -- Birkhoff's _Lattice Theory_ -- is a law of the types,
the complement of a union the meet of the complements and the complement of a
meet the union of them [FCB08, Lem. 6.2]. The
relation reads a complemented union or meet as a subject with its complement
pushed one level in, as a lazy normalization pushes a negation no further than
the question in hand needs [BBC+26, §6.2, p. 9], and takes that reading where it
is the supertype or holds it as a member; a narrowed meet related to a
supertype reads a complemented union among its members so too, and a
complemented meet all of whose conjuncts but one are members as that conjunct's
complement, the complement within a universe. A pair the rules decline, and a set the
emptiness does, is read once more with its complements read against each other: a
complement whose every member is a complement as what those are of, and a member of a
meet or a union beside the others, which hold or fail where it is asked
(`complements_canceled`), each reading taking nodes away. One still open is read with
its complements pushed to the atoms they stand on (`complements_pushed_to_atoms`), a goal
the asking by leaves leaves open in both spellings too
(`a_meet_read_by_its_complements_below`), and
a meet still open a branch of one of its unions at a time and then of another
(`empty_a_branch_at_a_time`), as meets distribute over unions, a pair whose
subject is such a meet a clause at a time (`asked_by_its_clauses`), and a pair still
open as the emptiness of its difference (`below_by_its_difference`). Two branches of a union
splitting one set by another, `(R ∩ B) ∪ (R ∩ ¬B)`, are read as the set `R` they split, by
distributivity and `B ∪ ¬B` being everything where `B` is a set. And a meet distributed over
a union passes over a branch another holds in the terms, `A ∩ B` beside `A`, as the node a
context makes redundant leaves the tree that holds it [LN26, §3.3] (`Branches::one_beside_holds`).
And a meet leaving out `n` constants is asked as one relation, its other members below the union
of the `n` [FCB08, §4.1], the meet of the complements being the complement of that union
[FCB08, Lem. 6.2] (`constants_left_out`).
**[LOAD-BEARING: lattice-theory]** — `crates/valgebra-core/src/ir.rs`, where a
schema is built in the lattice normal form, and the property suites that check
each claimed equivalence against membership rather than asserting it.

SOURCE: §13.2 "**The laws hold by construction**"; §2 "every combinator builds the normal"

IMPLEMENTED-BY: decision.rs::a_meet_read_by_its_complements_below, decision.rs::Schema::union_complement_is_empty, decision/readings.rs::Schema::region_set, decision/emptiness.rs::intersection_verdict, decision/emptiness.rs::meet_through_a_reference, descr/polar.rs::PolarUnion::intersect, descr/polar.rs::complement_all, descr/polar.rs::product, descr/lower.rs::descend, descr/lower.rs::refinements_within_the_rest, descr/lower.rs::narrowed_parts, ir.rs::Schema::union_within, ir.rs::Schema::meet_within, ir.rs::Schema::complement, kind.rs::Region::union, kind.rs::Region::intersect, kind.rs::Region::complement, oracle.rs::has_complementary_pair_within, oracle.rs::complemented_members, valgebra-py/src/check/walk.rs::check_intersection, valgebra-py/src/check/index.rs::in_its_records, valgebra-py/src/check/walk/tags.rs::Records, valgebra-py/src/check/walk/tags.rs::Records::by_its_kind, decision.rs::pushed_complement_is_placed, decision.rs::merged_split, decision/emptiness.rs::narrowed_by_its_members, decision/emptiness.rs::narrowed_meet, ir.rs::Schema, descr/polar.rs, descr/polar.rs::PolarUnion::union, descr/lines.rs::Line::complement, descr/sets.rs::escapes, oracle.rs::has_complementary_pair, decision/emptiness.rs::shares_nothing_beside, decision/emptiness.rs::complements_pushed_in, ir/transform.rs::Schema::complements_canceled, ir/transform.rs::Schema::complements_pushed_to_atoms, ir/transform.rs::Schema::complements_pushed_to_ask, decision/emptiness.rs::Schema::empty_a_branch_at_a_time, decision.rs::Schema::asked_by_its_clauses, decision.rs::Schema::below_by_its_difference, decision/emptiness.rs::Branches::one_beside_holds, decision/emptiness.rs::constants_left_out

HELD-BY: a_field_lies_below_its_split_by_a_keyword_of_json_schema, a_field_lies_below_its_split_by_atoms_nothing_relates, a_meet_is_read_by_the_meets_it_complements, a_part_is_below_its_own_split, test_an_object_lies_below_its_split_by_a_keyword_of_one_property, laws.rs::the_lattice_laws_hold_of_the_sets, test_union_commutativity, test_absorption, test_the_complement_laws_hold_of_every_drawn_schema, a_reference_the_definitions_resolve_is_read_at_its_fixpoint, a_callback_inside_a_resolved_body_refuses_the_reference, a_complement_is_below_its_complements_pushed_in, a_set_is_below_its_own_split, a_complement_the_relation_empties_is_read_empty, a_meet_of_guards_reads_as_the_meet_of_their_branches, a_reference_and_its_complement_meet_in_nothing, a_complement_among_a_meet_s_members_is_pushed_in, a_narrowed_meet_holds_the_values_its_meet_holds, test_a_complement_pushed_in_leaves_the_values_it_held, complements_canceled_keep_the_set_in_fewer_nodes, complements_are_read_against_each_other, complements_of_meets_and_of_complements_are_their_unions, complements_pushed_to_atoms_keep_the_set, complements_are_pushed_to_the_atoms_they_stand_on, test_the_relations_prove_the_laws_of_a_boolean_algebra, test_no_law_of_a_boolean_algebra_is_refuted, a_branch_is_held_where_the_terms_say_so, a_meet_keeps_each_branch_of_a_union_out_of_order, a_branch_is_searched_for_as_every_pair_is_read, a_meet_of_fewer_is_searched_for_beside_a_longer_one_alone, a_tower_is_distributed_in_steps_its_levels_count, a_branch_is_searched_for_beside_a_long_list_as_it_is_scanned, a_complementary_pair_is_found_in_a_long_list_as_in_a_short_one, a_long_list_pushed_in_is_placed_as_a_short_one, the_constants_a_meet_leaves_out_are_one_relation

**A universe is a set, and the algebra below it is Boolean again.** A
set-theoretic interpretation is a domain and a map into its subsets
[FCB08, Def. 4.1], and for a set `u` the sets below it form a Boolean algebra
with `u` for its top and `u ∧ ¬s` for the complement of `s`: `s ∨ (u ∧ ¬s) = u`
and `s ∧ (u ∧ ¬s) = ∅` where `s ≤ u`. Restricting the domain to `u` therefore
reads every term as its meet with `u`, and `s ≤ t` in the restricted model is
`u ∧ s ∧ ¬t = ∅`, one question of the model this tree already decides. So a value
model whose values embed in Python's takes a set for its top and a frontend for
its keywords, and no parameter on the algebra: JSON's values are what `json.loads`
returns ([the universes page](../explanation/universes.md)), and a number spelled two ways is two
Python values that every set the frontend builds admits together. TOML's are what
`tomllib` returns, so one JSON Schema denotes two sets: `{"type": "integer"}` holds
`1.0` over JSON's values and not over TOML's, where it is a float, and the two
frontends differ where the algebra does not.
**[LOAD-BEARING: a-universe-is-a-set]**

IMPLEMENTED-BY: ir.rs::Schema::meet_within, ir.rs::Schema::complement, decision/emptiness.rs::intersection_verdict

HELD-BY: the_sets_below_a_universe_are_a_boolean_algebra, test_the_sets_below_a_universe_are_a_boolean_algebra, test_a_value_outside_the_universe_is_outside_every_set_below_it, test_a_number_written_two_ways_is_admitted_alike, test_the_laws_hold_below_a_second_universe, test_one_keyword_denotes_a_set_per_universe

**Stone's representation theorem (1936).** Every Boolean algebra is isomorphic to
an algebra of sets. **[GUIDING: stone-duality]** — the license for treating the scalar fragment
as a bitset over disjoint regions, which is what makes emptiness and subtyping
exact there ([the decision page](decision.md)).

## Semantic subtyping

**Frisch, Castagna & Benzaken, "Semantic Subtyping" (JACM 2008).** The model
valgebra *is*: value sets with union, intersection and negation, where subtyping
is `[[s ∧ ¬t]] = ∅` [FCB08, §4.1]. **[LOAD-BEARING: semantic-subtyping]**, with a qualifier: `is_subtype_of` is
**not** that reduction applied uniformly. It is a structural procedure whose arms
decompose each pair by shape, and it calls emptiness where no shape is available
to recurse into -- the two lattice bounds, and a complement on the right -- and on
the subject of every refutation, which the witness guard (`witnessed` in
`decision.rs`) reads before it believes one. Everywhere else the arms decide
directly, and the set representation answers where they decline. The arms are
rules of the kind a rule-based inclusion of JSON Schema states: an uninhabited
subject is below everything [BBC+26, (uninhabited)], a union is below a schema
where each member is [BBC+26, (anyOf-l)], one empty by a part of it left out
(`below_by_its_branches`), a schema is below a union where it is
below one member [BBC+26, (anyOf-r)], and for a dataclass the members its own instance
may be in are asked first (`a_dataclass_below`), and a sequence is below a sequence
position by position [BBC+26, (array)]. The placements the terms make on their
own -- one term, a subject among a union's branches, a supertype among a meet's
members -- are never refused for want of a step, as a rule-based inclusion
proves the reflexive case in linear time [BBC+26, §6, p. 8]. Equality is asked
before the budget, and the two memberships first among the rules that read a
union or a meet and again where the budget is spent. Where both deciders
decline a pair whole, they are asked of its parts by the same two rules: each
member of a union subject, and the subject against the branches of a union it
shares a value with -- and by the meet's: the subject against each member of a
meet, the intersection of their sets [FCB08, Def. 4.1], one member refuted by
either decider refuting it beside a member neither reads. Where every decider declines, the pair is asked in the
spellings `a ⊆ b` has as `a ∧ ¬b = ∅`, the identity of [FCB08, §4.1]. A difference holding a whole kind refutes
it, and against a complement the meet of the two is asked below the empty set
and the pair from its other side, all of them goals over the query's signed
subterms. The identity is read the other way too: at the root of a question
every decider declines, a meet holding complements of sets is asked, a
complement at a time, as the relation of its other members below that
complement's set, the other complements among them, so `a ∧ ¬b ∧ ¬c = ∅` is
`a ∧ ¬b ⊆ c` and `a ∧ ¬c ⊆ b` [FCB08, §4.1], and a complement as the universe
below its inner set [FCB08, Def. 4.1], by `is_empty`, by the relation below the
empty set, and by the relation's two lattice bounds alike: a meet or a
complement read empty is below every supertype, and a subject below a complement
is asked through its meet with the inner set. A question's asking by leaves reads the
identity of every goal under it: a meet holding the complement of a union is
asked as its other members below that set and the supertype, `a ∧ ¬b ⊆ c` as
`a ⊆ b ∨ c` [FCB08, §4.1], and its emptiness as the same with nothing for `c`.
And a subject below a table of
constants is asked as its meet with the table's complement, read as `is_empty`
reads it. A Boolean term of length bounds over one base is read as the lengths
it holds, a complement holding every value outside the base besides
[FCB08, Def. 4.1], so two such terms are related by the difference of their
intervals and a meet of them is empty where its intervals are. A meet holding
a class is empty where the bindings place the class below the complement of
the other members' meet, the identity of [FCB08, §4.1] with `¬¬R` the set `R`
[FCB08, Def. 4.1], asked of an enumeration a member at a time. `t ≤ s` holds
exactly where no value of `t` is outside `s` [FCB08, §4.1], so a subject of
finitely many constants is read value by value where the rules decline, and a
`str` under a pattern that lists its words a word at a time where no table holds
them: one value outside refutes the pair, and every value inside proves it. A constant's
type is a singleton [FCB08, p. 17] and a container's shape is not, since it holds the
instances of the container's subclasses, so a container inside proves only where the
supertype names no class, and no constant as the key of a mapping's clause. A supertype
holding code of the caller's proves nothing so, since a second call may answer
differently, and a value refutes through it at its bounds
([below](#gradual-typing)). Failing that, a value the subject admits and the supertype refuses
is a member of `a ∧ ¬b` and refutes the pair [FCB08, §4.1], and one is searched
for there, before the readings past the rules: the goals `a` and `¬b` are read
together, the negation pushed through each operator by not-rewriting
[ABC+22, §5.2], and a value is built of its parts' values, each container from
goals on its parts [ABC+22, §6.2], so outside a list of `X` is a list holding one
value outside `X`. The patterns and the lengths a string has to meet or to miss come to
one regular language, by intersection and complement [ABC+22, §3.4.2], and a shortest
word of it is the string. A goal of one kind is met by every value of another
[ABC+22, §3.3] and dropped, and the value under one key meets every record's
schema for it [ABC+22, §6.3], so a key a record requires under constants keeps
the ones every record leaves it. A container is filled to the least its goals ask of it, a
key at a time and each one apart from those held [ABC+22, §6.3.4], `1` and `1.0` counting as
one. An integer outside `n` others is sought among the ones beside each of them, more than `n`,
so one is no value left out [ABC+26, §5.5.2]. The walks judge the value, so one wide of the difference refutes nothing. A pair still open is asked as the reduction itself: it holds where
the emptiness reads `a ∧ ¬b` empty [FCB08, §4.1] (`below_by_its_difference`), a
member of the subject's union and a conjunct of the supertype's meet at a time, asked
only where a side holds a meet, since a union of atoms is its own normal form
[FCB08, Lem. 6.2], and of a supertype that may hold an object of no kind, as the universe
does. The reduction is read the other way too: `a ∧ ¬b ≤ c` is asked as `a ≤ b ∨ c`
[FCB08, §4.1] where `b` and `c` hold one container's values, whose parts the split of a
product or a record reads with both on one side (`a_meet_below_what_it_leaves_out`). So is `a ≤ (d ∧ ¬b) ∨ c`
where `a ≤ d`, as `a ∧ b ≤ c`: what a branch leaves out of the subject, asked of the other
branches (`inside_what_a_branch_leaves_out`).

Last, a subject holding a value is outside a set it shares none with, every value of it
being in the difference [FCB08, §4.1]. It is asked of each goal the question reaches, since
two lists share the empty one whatever their items are
(`outside_what_it_shares_nothing_with`). And two records are told apart by how many entries
they hold, among a question's leaves.

SOURCE: §13.0 "**Subtyping is semantic, not syntactic.**"; §3 "Status: the set-theoretic model is"

IMPLEMENTED-BY: valgebra-py/src/difference.rs::Search::filled, decision/emptiness.rs::Schema::emptiness_asked_further, valgebra-py/src/finite.rs, valgebra-py/src/finite.rs::stand_for_their_shapes, decision/constraints.rs::listed_words_keep_to, decision.rs::Schema::witnessed, decision.rs::Schema::a_dataclass_below, decision.rs::leaves_a_value_out, decision.rs::Schema::below_by_its_difference, decision.rs::holds_a_meet, decision/emptiness.rs::a_class_below_the_complement_beside_it, decision.rs::Schema::bounds_the_pair, decision.rs::Schema::below_by_emptiness, decision.rs::Schema::shares_no_value_with, decision.rs::Schema::verdict_beside, decision.rs::Schema::below_a_union, decision.rs::Schema::subtype_by_shape, decision/products.rs::linear_subtype, kind.rs::Region::subset_of, verdict.rs::Relation::of_difference, decision.rs::Schema::meet_below, decision.rs::placed_by_membership, decision.rs::Schema::decided_by_parts, decision.rs::Schema::decided_as_respelled, decision.rs::a_meet_below_what_it_leaves_out, decision.rs::Schema::inside_what_a_branch_leaves_out, decision/readings.rs::Schema::is_below_what_it_leaves_out, decision/readings.rs::Schema::beside_what_it_leaves_out, decision/emptiness.rs::Schema::below_the_set_it_complements, decision/emptiness.rs::Schema::below_one_complement, decision/emptiness.rs::Schema::complement_of_the_universe, decision/lengths.rs, decision.rs::Schema::union_below, decision.rs::Schema::below_each_member, decision.rs::Schema::below_the_branches_it_can_meet, decision/lengths.rs::lengths_of, decision/lengths.rs::ByLength::relation_to, decision.rs::Schema::or_bounded, decision/readings.rs::an_item_outside, decision.rs::Schema::a_side_with_no_value, valgebra-py/src/oracle.rs::PoolRelations::finds_outside, valgebra-py/src/difference.rs, valgebra-py/src/difference.rs::a_value_outside, valgebra-py/src/difference.rs::Search::read, valgebra-py/src/difference.rs::pin, valgebra-py/src/difference.rs::Search::split, valgebra-py/src/difference.rs::Search::sequence, valgebra-py/src/difference.rs::Search::collection, valgebra-py/src/difference.rs::Search::record, descr/lower.rs::a_text_apart, decision.rs::below_by_its_branches, decision.rs::Schema::is_below_as_it_is_written, decision.rs::Schema::outside_what_it_shares_nothing_with, valgebra-py/src/difference.rs::Search::another, valgebra-py/src/difference.rs::Search::ints

HELD-BY: a_container_is_filled_within_the_steps, a_set_is_outside_one_it_shares_no_value_with, a_record_of_more_entries_is_outside_one_of_fewer, a_container_is_filled_with_parts_of_its_own, a_dict_is_filled_with_keys_every_map_takes, test_a_container_is_refuted_at_the_least_it_holds, test_an_object_lies_below_its_split_by_a_keyword_of_one_property, a_meet_is_asked_beside_what_it_leaves_out, a_meet_less_one_list_is_read_as_the_relation_is, a_part_is_below_a_branch_that_leaves_out_what_another_holds, test_a_container_is_below_the_union_its_part_is_below, a_branch_that_may_leave_out_more_is_passed_over, a_branch_that_leaves_a_set_out_is_read_by_what_it_leaves_out, a_field_lies_below_its_split_by_a_keyword_of_json_schema, what_lies_below_two_sets_lies_less_one_below_the_other, test_what_is_left_of_a_set_lies_below_the_rest_of_its_cover, two_sets_of_one_container_are_told_from_two_of_two, a_set_a_bound_names_is_tried_as_the_value, test_a_subject_of_finitely_many_values_is_related_by_each, a_container_stands_for_its_shape_where_no_type_is_read, test_no_shape_is_proved_below_a_set_that_leaves_a_subclass_out, test_a_proof_holds_of_every_instance_of_a_subclass, a_pair_is_asked_as_its_difference, a_union_is_asked_as_its_difference_a_member_at_a_time, a_set_is_below_another_where_their_difference_is_read_empty, a_list_past_every_table_is_read_a_word_at_a_time, a_text_read_apart_is_a_shortest_of_its_group, a_scalar_is_found_beside_what_the_goals_name, a_collection_is_found_by_one_part_or_by_its_size, a_dict_is_found_by_a_key_or_an_entry, a_key_is_found_where_the_clauses_part, a_goal_the_kinds_left_settle_asks_nothing, the_records_two_unions_share_are_found_in_a_look_at_each, a_key_is_pinned_to_the_constants_every_record_leaves_it, the_two_deciders_agree_under_an_oracle, a_meet_holding_a_class_is_empty_below_the_complement_beside_it, a_meet_holding_the_complement_of_the_json_values_is_empty_below_them, the_rest_holds_the_other_complements, a_value_of_the_rest_outside_one_inner_set_is_a_value_of_the_meet, the_complement_of_a_predicate_is_kept_in_the_rest, a_meet_holding_two_complements_is_its_rest_below_either, a_meet_is_asked_below_what_it_leaves_out, an_object_of_one_alternative_is_told_from_one_of_another_property, test_the_two_deciders_are_measured_against_each_other, subtyping_is_sound_over_the_structural_fragment, a_placement_by_identity_spends_no_step, a_union_is_decided_a_part_at_a_time, a_meet_supertype_is_decided_a_member_at_a_time, test_a_meet_is_refuted_by_one_member_beside_one_no_decider_reads, a_pair_declined_as_written_is_asked_in_its_other_spellings, a_meet_disjoint_from_a_meet_is_refuted, a_value_refutes_only_from_inside_the_subject, a_meet_with_the_tables_complement_the_walk_alone_reads_empty_proves, a_meet_with_the_tables_complement_the_relation_alone_places_proves, a_branch_empty_by_a_part_is_left_out_of_a_subject, a_dataclass_is_refuted_below_a_union_no_branch_of_which_holds_its_instance, a_cover_the_rules_refute_is_not_lowered, a_meet_is_asked_as_the_difference_of_a_pair_a_conjunct_at_a_time, test_a_finite_subject_is_proved_by_its_values

The distinction is not pedantry. A rule stated as the reduction and implemented
structurally has a hole wherever an arm is missing, and the reduction's name over
the top is what stops anyone looking for one.

On the expectation to hold of a rewriter, the paper offers an observation
[FCB08, §2.2], not a theorem, and it is about a syntactic rule set:

> Forgetting any of these rules yields a type system that, although sound, does
> not match (i.e., it is not complete with respect to) the intuitive semantics of
> types.

A rewriter missing rules is sound and incomplete. Reading that shape onto this
tree's normal form is **valgebra's reasoning, not a result of the paper**, and it
is why [the decision page](decision.md) states soundness as the contract and
treats completeness as a measured, growing property rather than a promise.

**Castagna, "Programming with Union, Intersection, and Negation Types"**
(arXiv:2111.03354, revised 2024). The modern synthesis. **[GUIDING: the-modern-synthesis]**

**Castagna, Duboc & Valim, "The Design Principles of the Elixir Type System"
(2023).** The same algebra in a production language, with the engineering
compromises stated. **[GUIDING: a-peer-implementation]** — the closest thing to a peer
implementation.

**Castagna & Duboc, "Guard Analysis and Safe Erasure Gradual Typing: a Type
System for Elixir" (2024).** The same system formalized, with its
implementation: a descriptor per kind of atom, a type of tuples kept as a union
of tuple atoms by distributing a negated tuple over its components "and likewise
for larger arities", and a gradual type as two static descriptors [CD24, §7.1].

## Sequences as a regular language

**Hosoya, Vouillon & Pierce, "Regular Expression Types for XML" (TOPLAS 2005).**
Regular expression types correspond exactly to tree automata, whose languages
are closed under union, intersection and complement, so a sequence type is a
first-class member of the algebra rather than an ad-hoc node.
**[GUIDING: sequences-as-a-regular-language]** — `Schema::Seq`, carrying a
`SeqShape`, is one node subsuming the homogeneous, fixed and prefix-plus-tail
forms for exactly this reason ([the schema IR page](schema-ir.md)).

It is guiding rather than load-bearing for the *IR's* sequences, and the gap is
the point: the general form is a regular expression over element schemas, and
the IR carries only the *linear* fragment — a fixed prefix and an optional
repeated tail — which is every shape the schema language can spell; a repeated
heterogeneous group has no syntax, which
[the decidability page](../explanation/decidability.md) records. The closure the paper
gives is at the schema level there, through union, intersection and complement
over the sequence node, rather than inside the sequence body. The automaton
construction over element sets is built one representation over, in
`crates/valgebra-core/src/descr/symbolic.rs`, and decides what the fragment
spells, a sequence below a union of sequence shapes included (the row *A
sequence is a regular language* below).

The same closure argument *is* load-bearing one kind over, for strings and
bytes. A `str` refinement's language is regular — a literal is one word, a
length bound is a symbol count, a pattern is itself — and the descriptor's word
component is a minimal deterministic automaton, canonically numbered. Union and
intersection are product constructions, complement is a flip of the accepting
states, and emptiness is a reachability walk; two spellings of one language have
one table, so `Regex("a")` is decided inside `Regex("ab?")` and equal to
`Literal["a"]`. The automaton for one pattern comes from `regex-automata`, which
the binding already depends on; the three set operations and the emptiness
decision are valgebra's, because that crate builds automata for searching and
offers no complement. It is asked for every match rather than for its default,
leftmost-first, which keeps only the match a search prefers: `a|ab` would lose
`ab`, and `a*?` every word but the empty one. The builder has no table for a
Unicode word boundary, and a pattern matched whole needs none at its ends: a
`\b` or `\B` leading or closing it asks about the first or last character
alone, so its set is the set between the ends met with one regular language per
end (`word_ends`). The set between is built from the parsed tree and never from
text printed off it, which `regex-syntax` writes as another pattern where a
repetition repeats a repetition: `(?:b+)?` prints as the lazy `b+?`. A law in
`crates/valgebra-core/src/descr/regular/tests.rs` holds each pattern's table to
the `regex` matcher the walk runs, boundaries at the ends and nested
repetitions included.

**The rule that splits a fixed-length sequence across a union** is the product
decomposition — [FCB08, Lem. 6.5] for pairs, in the backtrack-free form Castagna
gives as `Φ` [Cas23, §2.1.4], and generalized to a fixed component count as the
proof of [Cas23, Lem. 4.7] generalizes the pair to every arity, over the
mappings of the branches to positions [Cas23, App. C.1], which the paper
explains for the arity-`n` case [Cas23, App. D].
**[LOAD-BEARING: a-sequence-splits-across-a-union]** — `product_subtype` in
`decision/products.rs`. It applies in subtyping, and emptiness reads only its case
with no negative product: a meet of sequences is the sequence of its items' meets,
empty where the meet at a position every value holds is, every sequence of the meet
read at once (`sequences_meeting`), the lemma with `N` empty, as an `allOf`
of arrays is one array of the items' meet [HSHP20, §4.2]. The lemma holds both ways, so
a meet of sequences alone, each position holding an item, holds the list of them. The rules ask a meet of
sequences as that one sequence, under every bound of the meet, a refinement being
its base met with the bound [JV20, §3.2], one union of sequences beside the meet
distributed and an item a neighbor's union holds absorbed [FCB08, Def. 4.1]
(`a_meet_of_sequences_as_one`): at every goal, after the readings of the meet as
written, a refutation it reaches read against the one sequence's value. So the same
relation asked as a meet with a complement is left to the set representation, which
decides it where the
difference fits the build bounds -- `tuple[int | str, int]` against its two
corners -- and declines past them. `Φ` characterizes the inclusion exactly, so
the rule refutes as well as proves -- a product with a value and no branch left
is outside the union -- where every member the rule sets aside holds none of the
subject's values; and a branch that shares no value with the narrowed product at
some position is dropped, which the same characterization makes exact, as a
branch of another container or arity drops out as a negative of another kind
does [FCB08, (5)]. The
emptiness of every component is asked at every level, where the paper asks the
product's once beside `Φ`, and in the asking by leaves a component only the set
representation reads is lowered alone, so a product whose whole set is past the
build's bounds holds a value where each component does (`a_value_the_leaves_read`),
and is empty where one component is, read a component at a time by `is_empty`
and by the relation alike (`a_part_read_empty`). Last, each component is asked as a
set alone is, those of a meet of products being the meets of their components
(`a_part_is_empty_alone`), so a product is read empty wherever a component is.
The branches of a union that agree in every part but one are asked as one branch
(`joined_at_a_part`). A union of products with a same projection is one product
[Cas24, §3.1, p. 12], so they join at a position, at a record's field and at an attribute,
and a meet distributes over a union [FCB08, Def. 4.1], so at a member of a meet and at a
refinement's base. A split and the set representation are asked of the products joined so
(`products_joined`). `Φ` reads what each branch leaves of the subject, which takes a complement of the
branch's part, and this reads none, so a part no complement is read of joins too. No
other part does: `[1, "a"]` is in `list[int | str]` and in neither list alone.

SOURCE: §13.1 "**The product decomposition.**"

IMPLEMENTED-BY: decision/products.rs::fixed_components, decision/products.rs::product_subtype, decision/products.rs::seq_splits_across_union, decision/products.rs, decision/emptiness.rs::sequences_meeting, decision/readings.rs::a_meet_of_sequences_as_one, decision/readings.rs::absorbed, decision.rs::one_container_below, decision.rs::Schema::verdict_as_one_container, decision/emptiness.rs::Schema::a_value_the_leaves_read, decision/emptiness.rs::Schema::a_part_read_empty, decision/emptiness.rs::Schema::a_part_is_empty_alone, decision.rs::joined_at_a_part, decision.rs::products_joined

HELD-BY: test_a_container_is_the_branches_one_part_is_cut_into, a_branch_joins_at_one_part_a_round, a_union_each_join_of_which_makes_the_next_takes_a_round_a_branch, a_wide_union_apart_at_one_part_is_joined_whole, a_sequence_of_one_length_is_the_product_of_its_items, a_part_is_below_its_own_split, test_a_schema_is_below_the_union_cut_at_one_of_its_parts, branches_apart_in_one_part_are_joined_there, branches_apart_elsewhere_are_not_joined, records_and_meets_apart_elsewhere_are_not_joined, a_union_cut_at_one_part_is_asked_as_the_branch_it_is, branches_joined_at_a_part_hold_the_values_of_their_union, a_fixed_sequence_splits_across_the_branches_that_share_its_shape, the_product_rule_is_lemma_6_5, test_a_product_splits_across_union_branches, the_product_rule_is_lemma_6_5_at_three_positions, the_product_rule_decides_every_covering_split, the_product_rule_decides_scalar_pairs_as_the_values_do, a_product_is_below_its_corners_and_refuted_by_a_missing_one, a_member_the_product_rule_sets_aside_withholds_its_refutation, a_meet_of_sequences_is_the_one_sequence_it_is_read_as, the_json_spelling_of_min_items_is_one_refined_list, a_list_of_at_least_one_word_is_refuted_below_a_list_of_records, one_sequence_beside_a_union_of_them_is_read_as_their_union, a_meet_of_sequences_below_a_meet_is_read_as_its_one_sequence, a_length_bound_tightened_below_a_meet_is_refuted, a_refutation_through_the_one_container_stands_on_its_value, a_meet_of_sequences_inside_a_one_sequence_question_is_read_as_one, a_product_beside_a_component_past_the_bounds_holds_a_value_by_its_components, a_product_beside_a_component_past_the_bounds_is_empty_by_its_components, a_container_is_empty_where_a_part_asked_alone_is, a_meet_of_containers_is_empty_where_its_parts_meet_is, test_a_container_is_empty_wherever_a_part_it_must_hold_is, a_product_splits_over_no_branch_of_another_container, a_meet_of_sequences_holds_no_value_past_what_its_lengths_say

## Records and maps

**Castagna, "Typing Records, Maps, and Structs" (ICFP 2023).** One node with
named fields plus default clauses subsumes the record, the homogeneous mapping,
the heterogeneous mapping and their combination.
**[LOAD-BEARING: records-maps-and-structs]** — `Schema::KeyedMap`, where a
closed record is no default clause and `dict[K, V]` is a single clause with no
fields. A field is read in `T⊥`, an optional one holding `⊥` [Cas23, §3.2], so
an absent key is outside a required field [Cas23, §3.2.1]; two map atoms meet
pointwise [Cas23, (12)] and are empty where a required label is empty [Cas23, (11)],
so a meet of maps whose clauses hold part of the strings is read at the names it
requires alone, a required field only the set representation reads being lowered alone in the
asking by leaves, where the record's whole set is past the build's bounds,
two mappings always sharing the empty dict [Cas23, fn. 11]; and one map is below
another one key type at a time [Cas23, Lem. 4.7]. A dict is a member where every
label holds its value or its absence and every other key what its part's default
allows [Cas23, (21)]. A set of dicts is a union of the atoms of
[Cas23, Def. 4.1], the complement of one a union of atoms again by
[Cas23, (13)], read in `T⊥` [Cas23, §4.1], where a label given its default is
one the notation may name or leave [Cas23, Def. 2.2]. An attribute record needs
none of the `S` a map atom carries: the paper's record types need no more of it
than whether it is empty [Cas23, Rem. 4.3].

SOURCE: §3 "The model behind `Schema::KeyedMap`"; §13.3 "**The representation Theorem 4.2 produces.**"

IMPLEMENTED-BY: decision.rs::Schema::holds_a_value_shallowly, decision.rs::Schema::shows_a_value, decision/emptiness.rs::Schema::a_value_the_leaves_read, decision/emptiness.rs::Schema::a_part_read_empty, decision/readings.rs::Schema::holds_its_prefix_alone_within, decision/emptiness.rs::intersection_verdict, decision/records.rs::keyed_map_meet_verdict, decision/records.rs::the_required_names_verdict, decision/records.rs::keyed_map_subtype, decision/records.rs::covered_between_them, decision/records.rs::entered, decision/records.rs::Labels::of, descr/maps.rs, descr/maps.rs::Wanted, descr/maps.rs::Search::assign, descr/maps.rs::MapAtom::absorbed, descr/maps.rs::MapAtom::emptiness, descr/maps.rs::MapAtom::meet, descr/maps.rs::MapAtom::complement, descr/maps.rs::MapLattice::narrowed_record, descr/records.rs, descr/records.rs::Atom::meet, descr/records.rs::Atom::emptiness, descr/records.rs::Atom::complement, descr/records.rs::Atom::tidy, descr/records.rs::RecordLattice::attribute, descr/values.rs::Field::top, descr/values.rs::Field::meet, descr/values.rs::Field::join, descr/values.rs::Field::complement, descr/values.rs::Field::emptiness, descr/lower.rs::map, ir.rs::Schema::record, ir.rs::canonical_fields, valgebra-py/src/check/walk/record.rs::keyed_map_scan, valgebra-py/src/check/walk/record.rs::keyed_map_asks_for_its_keys, valgebra-py/src/check/walk/record.rs::keyed_map_matches_json, descr/values.rs::Field, decision/readings.rs::Schema::admits_the_empty, decision/readings.rs::Schema::disjoint_with, decision/readings.rs::tagged_unions_disjoint, decision/readings.rs::parts_every_value_holds, decision/emptiness.rs::Schema::a_part_is_empty_alone, decision/records.rs::clauses_below_a_field

HELD-BY: the_lattice_laws_hold_of_the_dicts, the_lattice_laws_hold_of_the_dicts_over_drawn_dicts, test_a_chain_of_typeddicts_forgets_no_key, test_a_record_is_proved_below_a_split_by_languages_only_where_the_walk_agrees, a_meet_of_maps_holds_only_the_dicts_of_both, a_meet_holds_the_dicts_of_both_over_drawn_dicts, an_emptiness_holds_no_drawn_dict, a_map_constrains_one_part_of_the_key_partition, a_key_of_whole_kinds_opens_the_parts_it_holds, a_product_beside_a_component_past_the_bounds_holds_a_value_by_its_components, a_product_beside_a_component_past_the_bounds_is_empty_by_its_components, a_meet_among_a_key_s_types_is_spliced_into_theirs, a_container_is_empty_where_a_part_asked_alone_is, a_meet_of_containers_is_empty_where_its_parts_meet_is, a_refined_record_meets_in_nothing_where_its_record_does, a_meet_of_patterned_maps_is_read_at_the_names_it_requires, the_required_names_decide_a_meet_as_its_dicts_do, test_a_field_is_refuted_beside_a_meet_of_mappings_split_by_patterns

**A union of records keeps at a key the union of their fields.** The projection
of a record type on a label is the least field type it keeps there, and over a
union it is the union of the projections [Cas23, (14)]. So where every record of a
union pins a key to constants, the union is below the record that holds the key
under all of them, and a value whose entry is none of them, or that leaves out a
key every record requires, is refused by that key alone. The walk reports the key
and no record's other fields, which the theorem says nothing of. A definition, a union
inside the union, and a rule or a meet over one hold the dicts of their records and no
others, so the walk reads the tags of those. A mapping keeps at a key the values of
the clauses that claim it. The projection is the least such type, so it grows with the
set, and a meet keeps at a key no more than each of its members does: an entry one member
refuses is refused by the meet. The converse fails, since the members may hold an entry
only in different dicts, and the walk then reports no key. A member that may hold a dict
outside every record leaves the union outside the joined one, and the walk reports no key
there.
**[LOAD-BEARING: a-tag-no-record-holds]**

IMPLEMENTED-BY: valgebra-py/src/check/walk/tags.rs::read_the_tags, valgebra-py/src/check/walk/tags.rs::Records::holder_of, valgebra-py/src/check/walk/tags.rs::Keeps, valgebra-py/src/check/walk/tags.rs::Records::kept_by_a_union, valgebra-py/src/check/walk/tags.rs::Records::kept_by_a_meet, valgebra-py/src/check/walk/tags.rs::Records::kept_by_a_dict

HELD-BY: a_meet_is_told_by_its_records_before_its_mappings, a_meet_tells_what_one_of_its_members_refuses, test_a_meet_of_mappings_tells_the_tags_none_of_its_dicts_holds, a_key_no_record_holds_is_the_report, a_key_that_tells_no_record_apart_names_none, a_tag_is_not_read_past_the_depth_bound, a_tag_is_read_through_what_stands_for_records, a_tag_names_one_branch_of_those_that_stand_for_records, a_branch_a_tag_names_reads_it_among_its_own, test_a_union_inside_another_reports_as_the_one_they_are, test_a_tag_no_record_holds_is_the_whole_report, test_a_tag_is_reported_only_where_no_other_branch_may_hold_it, test_every_key_no_record_holds_is_reported

**A clause over the complement of the other keys is their refusals.** A key is
outside a union of key types exactly where it is outside each, and in a type or
in its complement and never in both [FCB08, Def. 4.1]. The wildcard's field gives
its type to the labels no other field or key type of the map names
[Cas23, §4.4]. So in `{P: V, Q: W, complement(union(P, Q)): U}` the walk asks `P`
and `Q` of a key once each and reads the last clause where both refuse it, and in
`{str: V, complement(str): U}` one type test finds the clause that governs the
key. A walk that stopped has refused nothing, and there the complement is walked.
**[LOAD-BEARING: a-key-is-asked-once]**

IMPLEMENTED-BY: valgebra-py/src/check/walk/record.rs::parted_by_kind, valgebra-py/src/check/walk/record.rs::asked_once

HELD-BY: an_open_mapping_reads_as_its_clauses_in_turn, a_key_is_asked_once_of_each_clause_beside_the_rest, a_parsed_object_reads_the_one_clause_its_keys_reach, the_rest_of_a_maps_keys_is_the_complement_of_the_others, a_key_asked_once_keeps_the_stop_recorded_before_it

**A gradual type is two static types** in Castagna & Duboc's implementation
[CD24, §7.1]. Every gradual `t` is `t_down ∨ (? ∧ t_up)` and is represented by
**two** descriptors, with the operations run on each separately. valgebra
carries one, because it has one type to carry: `typing.Any` builds the top with
a spelling beside it, a spelling is what `repr` reads to print and the sharing
table (`ir/intern.rs`) reads to keep the two apart, no relation or law reads it,
and the two spellings lower to the same descriptor. The pair exists so that
every lattice rule can exclude a gradual case; having no such case does the same
work by having nothing to exclude. **[NOT-REACHED: one-descriptor-one-type]**

SOURCE: §13.5 "There is one descriptor because there is one type"

IMPLEMENTED-BY: ir.rs::Spelling

HELD-BY: the_two_spellings_of_the_top_lower_to_one_descriptor, the_two_spellings_of_the_top_are_not_one_node

**The backtrack-free record rule, [Cas23, (17)] and [Cas23, (22)].** A record
below a union of records is decided by `Φ`, which narrows the record by one
member a level and a label at a time, building the difference at that one label
alone, and never backtracks [Cas23, §2.1.4].
**[LOAD-BEARING: a-record-splits-across-a-union]** —
`keyed_map_splits_across_union` in `decision/records.rs`: the product rule's
shape one component over, the defaults compared part by part as [Cas23, (22)]
compares them, and the clauses placed in the key partition by the set
representation's own `key_cover`, so the two deciders agree on which key falls
where. Its emptiness reading, `keyed_map_minus_keyed_maps`, answers
`R ∧ ¬R₁ ∧ … ∧ ¬Rₙ` the same way, so the two routes to one inclusion do not
part. Two points are the tree's own. A member set aside on a default that
escapes it refutes only through an infinite part of the partition:
[Cas23, Thm. 4.5] proves (22) under the hypothesis [Cas23, §4.4] makes of every
key type, that it is infinite, and the paper says the hypothesis "is actually
used" -- the proof of [Cas23, Lem. 4.7] takes a key of the part no label names
[Cas23, App. C.1]. `None` has one key and `bool` two, where the paper would
write their keys as labels. And a label narrowed to a table of constants minus
constants is read as the set it leaves (`FiniteMeet` in `decision/literals.rs`),
without which a tag of literals would decline at its first narrowing. `Φ` is
read in the if-then form [Cas23, (19)] gives it, in `T⊥` [Cas23, §4.1], a label
narrowed as [Cas23, (13)] narrows it and an absence outside a required label
[Cas23, §3.2.1], with the paper's base case `false` [Cas23, (18)] and
[Cas23, (17)]'s `R ≤ 0` read as [Cas23, (11)] reads emptiness; its emptiness
reading is the meet of records with negated records the paper decides `Φ` on
[Cas23, §4.3], the positive records moved into one record R◦ by their pointwise
meet [Cas23, (12)] (`record_of_maps`), a label to the meet of what each record
reads under it and absent only where each allows it [Cas23, §4.1], met from
the records that label it and the defaults of the rest, each once, a meet
being the set of its members [FCB08, Def. 4.1] (`labels_met`); and a meet of
records is asked below a record or a union of them as R◦ (`keyed_meet_below`).
A member of another shape beside the records is left out, the meet being below
the records, so both readings then prove and do not refute; and a meet holding
a record whose clause the key partition cannot hold is empty where the set
representation reads the rest empty, a meet being below the members it keeps
[FCB08, Def. 4.1] (`empty_without_the_maps_unread`). A record against one record, both
deciders having declined the pair, is asked a shared field at a time by the
set representation, and a field refuted refutes the record where the subject
holds a value, one record on each side of [Cas23, Lem. 2.3]. A meet of records
alone, one of them open, is R◦ for its emptiness too, an atom built from
schemas wanting no value: empty where a label it requires has none and
inhabited where each has one [Cas23, (11)], the dict of those labels being in
every record (`keyed_map_meet_verdict`). Where some of the records are refined it is R◦
under every constraint, a refinement being below its base [JV20, §3.2]. Lengths alone hold
a value of it exactly where one of them is a number of keys a dict of R◦ has, from its
required labels up to every label and key of a part whose type holds a value, each entry
being read alone [Cas23, (21)] (`refined_maps_verdict`). Beside a member of another shape only the
emptiness stands, the meet being below its records [FCB08, Def. 4.1], and R◦ is read
of a question every other reading declined
(`maps_meeting_in_nothing_beside_a_member`). A name one record requires and another
leaves out empties their meet whatever their types are, the label present in every dict of
the one and absent from every dict of the other [Cas23, (11), (12)]. Each clause's key is
asked of the one name (`leaves_the_name_out`), a pattern by its automaton where it has no
table (`Matcher`), so no set is built of a record. A name one requires at a type that shares
no value with the types the others give it empties the meet too, and a record that does not
declare the name gives it at most the types of its clauses together
(`maps_apart_at_a_type`). A meet of records beside a length bound over every mapping is R◦
under the lengths it counts, every name of a closed R◦ required where the least
length counts them all and R◦ closed to its required names where the greatest
counts those (`the_record_a_length_leaves`), a proof through it standing. A branch of the
union that names a union is read as that union's branches in the asking by leaves, a
definition being the set it names (`with_the_branches_named`), so a record splits across
one record and the dicts of the JSON values. The branches are read by the labels they are
apart from the subject in, the fewest first (`nearest_first`), since `Φ` takes them in any
order [Cas23, (22)] and asks the rest once a label.

SOURCE: §13.3 "`keyed_map_splits_across_union` runs `Phi` beside the one-map rule"

IMPLEMENTED-BY: decision.rs::Schema::splits_across_union, decision.rs::nearest_first, decision/readings.rs::with_the_branches_named, decision/records.rs::keyed_map_splits_across_union, decision/records.rs::keyed_map_minus_keyed_maps, decision/records.rs::maps_meeting_in_nothing_beside_a_member, decision/records.rs::maps_apart_at_a_type, decision/records.rs::split_across, decision/records.rs::finite, decision/records.rs::Defaults, decision/records.rs::defaults_against, decision/records.rs::Slot, decision/records.rs::Slot::below, decision/records.rs::Slot::without, decision/records.rs::Slot::apart, decision/records.rs::Labels::names_with, decision/records.rs::Labels::base_case, decision/records.rs::phi, decision/records.rs::record_of_maps, decision/records.rs::labels_met, decision/records.rs::keyed_meet_below, decision/records.rs::record_of_maps_verdict, decision/records.rs::refined_maps_verdict, decision/records.rs::empty_without_the_maps_unread, decision/records.rs::a_shared_field_refuted_by_the_sets, decision/records.rs::the_record_a_length_leaves

HELD-BY: test_a_container_is_the_branches_one_part_is_cut_into, a_record_lies_below_its_corners_joined, the_branches_of_a_split_are_read_the_nearest_first, a_record_cut_into_ranges_is_walked_once, a_record_splits_across_a_union_a_definition_names, a_names_meet_is_the_meet_of_every_maps_slot, a_wide_meet_of_maps_reads_each_name_from_the_maps_that_label_it, a_record_is_refuted_a_shared_field_at_a_time_past_the_node_bound, a_record_the_partition_cannot_read_is_left_out_of_the_meet, maps_that_meet_in_nothing_are_empty_beside_a_member, a_name_one_map_requires_and_another_leaves_out_empties_their_meet, a_required_name_of_types_apart_empties_the_meet_of_two_maps, test_a_map_leaving_out_a_name_shares_no_dict_with_a_record_requiring_it, test_a_map_the_partition_cannot_read_is_left_out_of_the_meet, a_record_below_a_union_of_records_is_the_rules_answer, a_record_split_stops_where_the_decision_budget_does, a_record_splits_across_the_records_that_fix_its_tag, a_record_splits_on_whether_a_key_is_present, a_member_apart_at_an_optional_label_is_dropped, a_member_set_aside_on_a_finite_part_keeps_only_the_proof, a_member_whose_default_the_rules_cannot_relate_is_set_aside, a_clause_the_partition_does_not_hold_declines_the_split, a_record_minus_the_records_that_cover_it_is_empty, a_record_split_agrees_with_the_set_reading, keyed_maps_met_are_one_record, a_map_minus_a_map_above_it_is_empty_beside_a_predicate, a_meet_of_records_beside_another_member_proves_or_declines, a_meet_of_records_splits_as_one_record, test_two_open_records_met_are_one_record, a_meet_of_maps_is_inhabited_where_the_record_they_meet_in_is, a_meet_of_records_holds_the_dict_of_its_required_names, test_a_meet_of_open_records_holds_the_dict_of_its_required_fields, records_met_over_a_fixpoint_are_related_as_their_one_record, test_records_met_over_a_guarded_fixpoint_are_related_as_one_record, a_length_bound_beside_a_record_leaves_the_record_it_counts, a_default_no_branch_holds_refutes_through_an_infinite_part, maps_meet_in_nothing_where_a_required_name_does, maps_met_under_lengths_hold_a_value_where_a_count_of_keys_does, a_predicate_beside_a_length_leaves_the_proof_of_an_empty_meet

The paper's model is a *quasi K-step function* [Cas23, Def. 4.6], named labels
and every other key given the default of the key type it falls in, the key types
a partition of the keys. valgebra's clauses need not be a partition — a key
belongs when **some** clause admits it and its value, in the walk and in
subtyping alike, and two clauses may claim the same key. That is valgebra's own
model rather than the paper's, and the paper says why it is not theirs: it
forbids overlapping domains in one map [Cas23, §4.4], and an overlap read at
face value makes a key in two domains satisfy both, a conjunction where valgebra
reads a disjunction. Neither reads the clauses in order: the paper rejects the
leftmost-match reading because a semantic subtyping relation disregards the
order of the fields. The set each node denotes is well defined; what it does not
have is the paper's canonical form, which is why the domain is the field list as
written.

## Recursion

**What makes `recursive` well defined is not a fixpoint theorem.** The values are
finite, so the immediate-substructure relation on them is well founded, and for a
guarded body `F` the statement `v ∈ X ⟺ v ∈ F(X)` is a *definition by
well-founded recursion on `v`*: each unfolding consumes one constructor of the
value, so the question about `v` is answered from strictly smaller questions.
Existence and uniqueness among sets of finite values follow from that induction —
no metric, no lattice, and no monotonicity. **This is the argument the walk
implements**, and it is why `recursive(lambda x: [complement(x)])` is well
defined although `complement` is antitone and the body has no monotone `F`.

**An attribute is computed, not a constructor of the value.** An attribute
record reads its fields with `getattr`, and that order is not the substructure
one: `(5).real is 5`, so an immutable integer is its own attribute, and a
property can return a new object at every read. A value whose attributes lead
back to it, or on without end, is outside the finite values the induction
ranges over, as a list that contains itself is. The walk answers neither way
for such a value: a protocol fixpoint whose one member `real` is the fixpoint
reports `recursion_loop` for `5`, and `recursion_limit` for an object whose
`real` is always new, under the fixpoint and under its complement alike. The
decision proves that fixpoint empty, which is its answer on the finite values.

Two theorems sit nearby and neither is the justification. **Banach's fixed-point
theorem** — "a contractile map over a complete metric space has a unique
fixpoint", quoted at [AC93, §3.3.2] — is the metric account of
recursive types, and its unique fixpoint lives among *infinite* trees, which the
walk never admits. **Tarski's fixpoint theorem (1955)** gives a monotone map on a
complete lattice a least fixpoint, and applies to the complement-free fragment,
where the inductive set is that least fixpoint. Both are
**[GUIDING: the-fixpoint-theorems-nearby]**.

**Nakano, "A Modality for Recursion" (2000).** The guardedness modality: a
recursion variable under a guard is productive, which the paper states as a type
expression proper in its variable [Nak00, Def. 8], [Nak00, Def. 9]. Castagna
asks the same of a recursive type as contractivity, every infinite branch
passing through infinitely many constructors [Cas23, Def. 2.1].
**[LOAD-BEARING: guarded-recursion]** for the *discipline* —
`occurs_unguarded_under` is that condition, with the structural constructors for
the guard, and it is what makes the induction above well founded.

SOURCE: §13.0 "Contractivity buys **well-definedness of the fixpoint**; regularity buys"; §13.4 "**Guarded recursion.** Nakano's modality"; §4 "for the *discipline* (`occurs_unguarded`)"; §4 "recursion is sound when the variable sits under a guard"; §4 "`Schema::occurs_unguarded` (the contractivity check)"

The paper proves soundness of a modal type system
by a step-indexed realizability argument; it states no theorem about contractive
maps, and citing one to it is an error this page is written to avoid.

IMPLEMENTED-BY: ir.rs::Guarded::join, ir.rs::Schema::guards_children, ir.rs::Schema::occurs_unguarded_under, ir.rs::Schema::union_within, oracle.rs::has_complementary_pair_within, valgebra-py/src/build.rs::tie_alias, ir.rs::Schema::meet_within, oracle.rs::denotes_a_set_within

HELD-BY: contractivity_requires_a_structural_guard, test_non_contractive_body_is_rejected, structural_constructors_absorb_the_guard, a_reference_under_only_combinators_is_unguarded, a_reference_the_definitions_resolve_is_read_at_its_fixpoint

[The schema IR page](schema-ir.md) records why the check's structural arms
compute nothing.

**A reference denotes the definition it names.** `Ref(i)` and `defs[i]` are one
set, so a fixpoint and its own unfolding are equivalent in both directions and a
caller who writes the body out by hand has written the same schema. That is the
**equirecursive** reading, which makes unfolding transparent, a type and its
unfolding each below the other [AC93, §3.2], and it is a choice: the
isorecursive one makes the two distinct types with a coercion between them, and
every relation is then about which side of that coercion a value sits on.
Pierce, *TAPL* ch. 20--21 is where the two are set beside each other; the
definitions table is the same shape pydantic-core's `definition-ref` has. So a
builder may apply to its placeholder only what commutes with putting the
fixpoint in its place. The constructors do, folding only identities that hold
whatever set the placeholder comes to denote.
**[LOAD-BEARING: a-reference-denotes-its-definition]**

SOURCE: §4 "an **equirecursive** reading"

IMPLEMENTED-BY: ir/transform.rs::Schema::unfolded, valgebra-py/src/check/walk.rs::check_ref

HELD-BY: test_a_reference_denotes_the_definition_it_names, test_the_unfolding_is_sound_in_both_directions, decides_recursive_subtyping_coinductively, a_reference_and_its_definition_are_one_set_over_drawn_definitions, test_a_fixpoint_and_its_unfolding_are_one_set

**A descent past the bound is an error, never a crash.** The walk unfolds to
`MAX_RECURSION_DEPTH` and reports `recursion_limit` past it, which converts any
unbounded descent -- a contractivity case the build check might miss, an exotic
mutual cycle -- into an answer rather than a native stack overflow. The JSON
path has a third bound, the parser's own nesting limit, which sits between the
unfolding bound and the descent bound: a document past the unfolding bound is
refused by the walk, and one past the parser's is refused as unreadable before
the walk sees it, so the descent bound is unreachable through a document;
[the limits page](../guides/limits.md) names the three regions. The conventional default, 128,
follows `serde_json`. **[LOAD-BEARING: the-depth-bound-reports-itself]**

SOURCE: §5 "converts any unbounded descent"

HELD-BY: test_every_entry_point_reports_the_bound_it_reaches, test_a_value_past_the_depth_bound_reports_the_bound, test_the_parser_and_the_walk_bound_a_document_in_that_order, test_the_order_of_the_bounds_is_the_schemas

**A value that contains itself is caught by identity.** The guard on the
descent path is a stack of `(id(value), ref)` pairs, entered and left level by
level, so a value reachable from
itself is refused with `recursion_loop` and a value that merely *repeats* is
not: a list holding two equal sublists is an ordinary finite value, and a guard
reading equality would refuse it. That is the coinductive reading observing a
regular tree, and the inductive one -- the finite values membership accepts --
is its dual. **[LOAD-BEARING: a-cycle-is-caught-by-identity]**

HELD-BY: test_a_cycle_is_caught_by_identity_rather_than_by_equality, test_a_value_containing_itself_reports_the_cycle

**A schema is the least system of its equations.** Its definitions are a system of
regular equations, one per definition, whose solution is a tuple of trees, and the
variables of such a system are minimized as the states of a finite automaton are
[AC93, §4.1.4]. A `repr` past its bounds prints that system: "For each node in the connected
component" the form of its own definition, "referenced nodes are kept as symbolic
references" [LN26, App. B.2]. The print is Moore's refinement read over text: every
definition starts in one class, and a round parts those that print apart under the
last one's classes, until none does. The classes are then numbered in the order their
texts sort in, which no table's numbering enters, so equal validators, whose
definitions differ by a renaming, print alike. A union's order is the text's too. What is
printed is the schema over one definition of each class, in its normal form: two members
that are one class are one member, and a set met with what becomes its own complement is
empty. Merging the definitions of a schema is building it over the merged ones, so the
constructors say what it is. The paper then inlines a node where that
shortens the text; here the expression is written wherever it is within the bounds, and
nothing is inlined past them.
**[LOAD-BEARING: a-schema-is-the-least-system-of-its-equations]**

IMPLEMENTED-BY: ir/transform.rs::Schema::identified, valgebra-py/src/render.rs::classes, valgebra-py/src/render.rs::least

HELD-BY: merging_definitions_is_building_over_the_merged, test_equal_validators_print_alike_in_both_forms, test_definitions_the_text_does_not_tell_apart_are_one_equation

**Amadio & Cardelli, "Subtyping Recursive Types" (1993).** Subtyping between
recursive types is decided coinductively over a **trail** of address pairs:
assume the goal, unfold, and a pair already on the trail is a local success
([AC93, §1.5], with the algorithm at [AC93, §4.4]).
**[LOAD-BEARING: recursive-subtyping]** — the assumption stack in
`crates/valgebra-core/src/decision.rs` is that idea, with terms where the paper
has addresses. A pair met again reads as its assumption only where a constructor
lies between the two, which makes the hypothesis one about a smaller value and the
reading an induction on it: contractive definitions are held to give that, and
under test every hit on the trail, on the references being resolved and on the
meets held open is asserted to (`goal_tests::goals::met_again`). The relation so
proved is the greatest fixpoint of the inclusion rules, which holds pairs no
finite derivation reaches, as Amadio & Cardelli's subtyping is the greatest
fixpoint of theirs [BH98, Thm. 4.1]; a set of pairs that holds the goal and that the rules
reduce to pairs of itself proves every pair it holds [BH98, §4.2]. So a chain is proved
below the union of the chains of an even and of an odd length, neither of which holds it:
the split of one link asks that goal again under the link. It relates
schemas, and the set a schema denotes is still the one the induction on finite
values defines.

SOURCE: §13.4 "for the trail idea, not arm for arm"

The arms are not the paper's: it decides an ordering over
`⊥/⊤/→/µ` and valgebra decides a lattice with no arrow.

IMPLEMENTED-BY: decision.rs::Schema::subtype_by_rules, decision.rs::Schema::left_reduces_below, decision.rs::Schema::below_a_reference, decision.rs::Cx::assuming

HELD-BY: a_chain_lies_below_the_chains_of_even_and_of_odd_length, a_chain_lies_below_the_chains_by_their_length, test_a_fixpoint_lies_below_fixpoints_that_cover_it_between_them, a_goal_met_again_on_the_trail_stands_under_a_constructor, a_reference_met_again_stands_under_a_constructor, a_meet_met_again_stands_under_a_constructor, a_goal_met_again_under_a_constructor_passes, decides_recursive_subtyping_coinductively,
test_recursive_subtyping_is_coinductive,
a_decision_leaves_the_trail_it_was_given,
a_decision_leaves_an_assumption_it_did_not_make,
an_assumption_is_read_as_the_pair_it_is,
a_proof_over_a_fixpoint_has_no_witness_against_it

**There is no arrow type, and the bootstrapping apparatus is not needed.**
Semantic subtyping's central difficulty is circular: types cannot be
interpreted as sets of values directly, because knowing which values inhabit a
type needs the type system, which needs subtyping, which needs the
interpretation -- and *arrows* are why. A `Callable[...]` here is an
`isinstance` check whose argument and return types are not enforced, and the
membership walk is structural and never consults `is_subtype_of`, so the naive
interpretation is available and the whole apparatus -- the universal model, the
extensional interpretation, the theorems that close the circle -- is machinery
this project does not need and does not have. The consequence is a license
rather than a lack. **[NOT-REACHED: no-arrow-type]**

SOURCE: §13.0 "**The circularity, and why valgebra escapes it.**"

HELD-BY: test_the_membership_walk_never_consults_subtyping, test_a_callable_annotation_erases_the_arrow_it_writes, test_every_variant_is_a_generator_a_representative_or_a_marker, test_no_column_names_a_variant_that_is_gone

**Emptiness is proved coinductively too** in Frisch, Castagna & Benzaken's
model: a *simulation* [FCB08, Def. 6.9] is "a self-justifying set, that is a
co-inductive proof of the fact that all its elements are equal to `0`".
**[GUIDING: emptiness-is-a-simulation]** — valgebra's emptiness recurses on the
structure and reads a cycle back to a visiting reference, or to a meet held open
on its path (`OPEN_MEETS` in `decision/emptiness.rs`), as uninhabited, which is
the inductive reading of the same fact over finite values.

Coinduction also governs the *value* side: a value that contains itself is
refused by identity rather than followed ([the walk page](walk.md)).

## Gradual typing

**Siek & Taha, "Gradual Typing for Functional Languages" (2006).** The dynamic
type is an atom with its own rules, not the top of the lattice, because a static
checker asks a second question of it — *consistency* at every site where a value
crosses between typed and untyped code. **[GUIDING: the-dynamic-type-declined]**
— a runtime
validator asks one question, membership, and to it the dynamic type is the top.
There is no `Dynamic` node: `typing.Any` builds `Schema::Anything` carrying a
[`Spelling`](../../crates/valgebra-core/src/ir.rs) that `render` reads to print
and the sharing table reads to keep the two apart, and no law or relation
reads, so every law and every relation sees the top
([what `Any` is](schema-ir.md#what-any-is)). The paper is kept here because
the reason it separates the two is the reason this project does not: it names
the question a validator has no site for.

**An opaque part is read at its two bounds.** A gradual type lies between its minimal
and its maximal materialization, the types its `?` read at the bottom and at the top
make, and one type is a consistent subtype of another where the minimal
materialization of the first is below the maximal one of the second [CD24, §2.2]. A
predicate, a class whose metaclass answers `isinstance`, and a definition holding
either name no set a relation can read, so a schema holding one is read as a type
with a `?` there: narrowed to the set it denotes at the least and widened to the one
it denotes at the most, a complement between them turning the one into the other, and
a record empty where a required key's schema is [Cas23, (11)]. A value of the
subject narrowed outside the supertype widened is in the difference of the pair
whatever the opaque parts are, so it refutes. The converse is not read: a pair that is
consistent is no inclusion, and stays undecided where nothing else decides it. A set
inside the least of another is a proof, though: it leaves no value in a meet with that
one's complement, whatever the opaque parts are, so `list[nothing] ∧ ¬list[C]` is empty
for any class `C`, and a pair the rules put below it is proved: the complement of
`Annotated[Literal["a"], P]` holds that of `Literal["a"]`. `Φ` splits a part of a product or a record the same way: past a branch it
leaves the part less the least the branch holds there, a predicate the part carries too
left out of the branch, since it admits the part's values as it stands. So a record is
proved below its split by a set beside a predicate, and below its split by the predicate
only at a part of constants, each asked of it: no split joins its two answers at a value no
schema names. And a set empty at the most it holds is empty:
a type is empty under every assignment of sets to its variables only where it is under the
one that gives each its most [LN26, §5.1], and that one names no predicate, so the sets read
it where they decline the set itself (`is_empty_at_the_most`). A pair is read so as its
difference is, `(a ∧ ¬b)⇑` being `a⇑ ∧ ¬b⇓` [FCB08, §4.1], and holds where the most its
subject holds is below the least its supertype does (`is_below_at_the_most`).
**[LOAD-BEARING: an-opaque-part-has-two-bounds]**

IMPLEMENTED-BY: ir/transform.rs::Schema::materialized, valgebra-py/src/finite.rs::bounded_by_facts, decision.rs::Cx::at_its_bound, decision.rs::Cx::at_the_least, decision.rs::Schema::below_the_least_it_holds, decision.rs::Cx::split_past, decision/emptiness.rs::Schema::below_the_set_it_complements, decision/emptiness.rs::Schema::is_empty_at_the_most, decision.rs::Schema::is_below_at_the_most, decision.rs::Schema::is_below_as_it_is_written

HELD-BY: a_pair_holds_where_its_two_bounds_do, a_subject_is_below_what_its_most_is_below, a_subject_over_the_top_is_below_the_least_its_supertype_holds, a_difference_is_read_beside_the_bounds_of_its_pair, a_pair_is_read_as_it_is_written_where_the_nearer_one_is_open, a_pair_read_whole_is_proved_by_its_bounds_or_by_an_empty_subject, test_a_set_below_a_schema_at_the_most_it_holds_is_below_it, a_set_empty_with_its_callbacks_taking_the_most_is_empty, a_part_is_split_by_a_set_and_by_no_callback, test_a_container_is_not_proved_below_its_split_by_a_callback, a_schema_lies_between_its_bounds_whatever_is_unknown, an_unknown_atom_is_cut_to_the_bound_its_place_asks, a_schema_is_bounded_by_the_atoms_that_are_facts, a_complement_of_a_callback_is_read_at_the_least_it_holds, a_meet_read_empty_holds_nothing_whatever_a_class_answers, test_a_set_inside_what_a_schema_holds_at_the_least_is_below_it, a_set_below_the_least_its_supertype_holds_is_below_it, test_a_set_that_leaves_a_constant_out_is_below_its_complement, test_a_pair_holding_a_predicate_is_refuted_whatever_it_answers, test_no_pair_is_refuted_that_a_reading_of_its_predicates_proves

**A pair with a predicate is related as one with a type variable is.** A variable is
assigned a set of values, and one type is below another where it is under every
assignment [CX11, (7)]. To a decider a predicate is such a variable: two places holding
one hold one set, and which set is not known. So a pair it proves is an inclusion under
every assignment, a pair it refutes is one under none, and a pair that two assignments
part is neither. Two are read, the ones that leave the most of the pair's difference and
the least. A type is empty under every assignment only where it is under the one "mapping
positive variables to 1 and negative variables to 0" [LN26, §5.1], and where each
predicate stands one way in the difference that one holds what every other leaves, since
every constructor but the complement is covariant. So a pair that holds there holds, one
that fails where the difference is least fails, and a pair the two part is undecided with
nothing more asked of it. A predicate is asked once a place, and nothing makes its answer
in a set and its answer in the set's complement one answer, so it is two variables, one for
its places outside the complements of a side of the pair and one for those under one:
`P & ~P` is not proved empty, nor `anything` below `P | ~P`. A variable both sides hold
stands both ways in the difference. Given one set it may part the pair and bounds nothing,
and given a set for each side it stands at the bounds again. A predicate a decider asks of
a constant the pair names is known there, so the sets that part a pair lie between the
constants it takes and every value but the ones it refuses, and an answer is given with
that predicate as it stands. One it may ask of a text of a pattern is given no assignment.
A class whose metaclass answers `isinstance` is a predicate over every value. An answer at
a constant is membership of it where the predicate ends with one result, as a pure
expression does [BGHL11, §2.3], since what it evaluates to there is what the set it denotes
says there [BGHL11, Lem. 1]. No reading tells a pure callable from another, so a proof at a constant
stands on the answer given, below `P` and below the split `P | ~P` alike, and one that
names no constant rests on no answer. Each constant has a type of its own [FCB08, §4.2], so
a type of finitely many is the union of theirs. Beside a predicate `bool` is asked as
`Literal[True, False]` and an enumeration as its members, and one set has one answer. The work goes
on to decide the pairs with variables, in a model where every type with a value has
infinitely many; here such a pair stays undecided where the readings leave it.
**[LOAD-BEARING: a-predicate-is-a-variable]**

IMPLEMENTED-BY: ir/transform.rs::Schema::assigned, valgebra-py/src/finite.rs::read_at_the_bounds_of_its_code, valgebra-py/src/finite.rs::read_by_the_constants_of

HELD-BY: an_answer_stands_under_every_assignment_of_the_predicates, a_set_less_itself_is_undecided_at_its_bounds, test_a_meet_is_empty_whatever_its_function_answers, test_a_set_less_itself_is_open_where_a_function_answers_two_ways, an_answer_stands_where_a_predicate_answers_a_set_and_its_complement_apart, an_assignment_gives_an_unknown_atom_one_set_wherever_it_stands, a_predicate_is_bounded_by_the_constants_it_is_asked_of, a_class_that_answers_for_itself_is_bounded_as_a_predicate_is, a_predicate_whose_answers_are_no_set_is_left_out, an_answer_at_the_bounds_of_its_predicates_stands_under_every_assignment, a_pair_is_read_at_the_bounds_of_each_place_its_predicates_stand_in, a_pair_open_to_the_rules_at_its_bounds_is_read_past_them_there, a_pair_is_asked_again_only_where_its_answer_stands_on_another, test_a_predicate_asked_of_a_value_decides_its_pair, test_a_pair_is_decided_where_its_predicates_bound_the_difference, a_pair_is_written_by_the_constants_of_its_finite_sets, test_a_finite_set_is_related_as_the_union_of_its_constants, test_a_constant_named_in_one_part_refutes_another, test_a_pair_answers_alike_however_a_finite_set_in_it_is_written, test_a_proof_by_a_constant_stands_on_what_its_predicate_answered

## Refinement types

**Jhala & Vazou, "Refinement Types: A Tutorial" (2021).** A refinement is a base
set narrowed by predicates. **[GUIDING: refinement-types]** — `Schema::Refine` is the shape without
the SMT machinery: bounds are compared through the oracle, and a user predicate
is opaque.

**A refinement is its base narrowed, and a predicate is opaque.**
`Refine { base, constraints }` denotes `{x ∈ ⟦base⟧ | every constraint holds}`,
a refined base type [JV20, §3.2], and a refinement with no base is no type of
that grammar [JV20, Fig. 3.1, p. 10]. So it is below its base whatever the
constraints say -- a subset does not depend on *which* subset -- and the base is
not below it, because that would need the predicate to hold of every value. A
predicate is compared by the object carrying it: two refinements over one
predicate are one set, and two over separately written predicates that agree
everywhere are undecided, since deciding them means deciding whether two Python
callables agree. Two refinements compare as refined base types do under
Sub-Base, by an entailment of their predicates [JV20, Fig. 3.4], here without a
solver: a bound or a step is entailed through the oracle one constraint at a
time, and a predicate only by itself. A set's shape and a closed record's keep
to lengths they do not write -- a set to the values its element holds apart, a
record to its fields -- and those entail a length bound as a written one does.
A length bound counting a record's names leaves the record of the keys it
counts: every name where a least length counts all of a closed record's, and
the required names alone where a greatest length counts those.
A sized base written bare is its refinement under no bound, every length being
at least zero, and is read as one.
The other direction needs a value: where a
refinement of `int` or of `float` is narrowed by steps and order bounds alone,
its values are the multiples of one step between a least and a greatest of them,
the bounds rounded in to the nearest multiple [HSHP20, §4.3], so its emptiness
is read exactly, a bound of the other holds of it where it holds of an end, and a
multiple the other's step does not divide refutes the pair. Where the base is a class
the value is one a bound gives, its operand or the value next to it, which the walk
says the set holds. Refinements of one base met are the base under the
constraints of all, as two JSON Schema numbers meet in one [HSHP20, §4.2], and a meet
holding members beside them lies inside that. One
order bound entails another by the transitivity of the order, an axiom of that
logic and here a fact of Python's `>=` to be read of the two operands: they are
compared where every value reads both on one line. Two datetimes of zones that
change their clocks are read by the clock or by the instant as the value's own
zone has it, so they are compared two days apart, past the difference of any two
offsets, or where one zone's clock and the instant agree; and two operands each
greater than the other are not. A
constraint is asked of one value at a time, so over a union base a refinement is
the union of its refined branches, the meet distributing over the union
[FCB08, Def. 4.1]; and a constraint is Python's own operation, whose error the
walk reads as a non-match, asked of the value a builtin's subclass holds, so
every kind the operand's type does not order is
empty under a bound, every kind but the numbers under a step, every kind but
`str` under a pattern, and `None` and the booleans under a length. A refinement
whose predicate is not well
sorted over its base is not a type at all [JV20, Fig. 3.3], and the frontend
refuses a constraint that can be asked of no kind of the base, and a predicate whose call
starts a computation rather than answering, which is no proposition. An order bound over
`str` or `bytes` is a regular set of words: Python orders two words symbol by
symbol, a prefix first, which is the byte order of their encodings, so the
words on one side of a bound are a chain over its bytes beside two sinks, a
complete table [DV14, §2] the set representation reads as it reads a pattern. A value a
predicate refuses is in the base and in every constraint asked before it, and the walk asks a
predicate last, so a union that a branch's predicate refuses reads neither again to report it.
**[LOAD-BEARING: a-refinement-narrows-its-base]**

SOURCE: §10 "the runtime check; the static/SMT side is"

IMPLEMENTED-BY: decision.rs::refinement_subtype, decision/emptiness.rs::one_refinement_of, decision/records.rs::the_record_a_length_leaves, decision/constraints.rs::constraint_entailed, decision/readings.rs::Schema::lengths_held, decision/readings.rs::Schema::length_refused, decision/emptiness.rs::the_refinements_of_one_base, decision/constraints.rs::numbers_keep_to, decision/constraints.rs::Multiples, descr/floats.rs::FloatMultiples, ir.rs::Schema::refine, valgebra-py/src/check/walk/scalar.rs::check_refine, valgebra-py/src/check/walk.rs::ruled, valgebra-py/src/check/walk/scalar.rs::kind_of_a_meet, carries.rs, valgebra-py/src/build/refine.rs::check_constraint_fits, valgebra-py/src/build/refine.rs::answers_when_called, valgebra-py/src/build/refine.rs::is_marker, valgebra-py/src/check/walk/scalar.rs::has_still_to_run, descr/lower.rs::refine, descr/lower.rs::refinements_within_the_rest, descr/regular.rs::Dfa::ordered_from, decision/emptiness.rs::a_member_shaped_past_the_bounds_beside_it, decision/readings.rs::Schema::a_refined_branch_refused, decision/emptiness.rs::refinement_verdict, decision/readings.rs::kinds_asked, decision/readings.rs::Schema::a_plain_value_of_one_kind, decision/readings.rs::kept_of, valgebra-py/src/oracle.rs::stand_on_one_line, decision/emptiness.rs::holds_a_bound_outside

HELD-BY: a_predicate_that_answers_later_is_refused, a_refinement_that_asks_what_its_kind_lacks_empties_a_meet, a_meet_holds_no_kind_a_constraint_cannot_be_asked_of, a_marker_is_no_schema_and_a_literal_names_it, test_a_marker_is_refused_where_a_schema_is_read, a_computation_still_to_run_is_no_answer_of_a_predicate, test_two_set_bounds_are_related_as_the_sets_they_admit, a_set_is_as_long_as_the_values_its_element_holds_apart, a_record_is_as_long_as_its_fields, a_length_bound_beside_a_record_leaves_the_record_it_counts, a_record_refined_by_lengths_is_the_record_they_leave, a_bound_beside_a_mapping_of_words_counts_its_words, test_a_length_bound_beside_a_record_leaves_the_record_it_counts, the_record_a_length_bound_leaves_holds_the_values_of_its_meet, a_length_the_supertype_leaves_out_refutes_at_any_size, a_sized_base_written_bare_reads_as_its_refinement, an_ordered_language_holds_the_words_python_orders_so, an_order_bound_over_words_lowers_to_the_words_it_admits, test_an_order_bound_over_words_is_decided_as_the_words_it_admits, test_a_refinement_is_its_base_narrowed_and_a_predicate_is_opaque, test_predicate_marker, test_every_cell_narrows_its_base_or_is_refused, a_step_is_refuted_where_one_of_its_multiples_is_outside, a_number_refinement_is_below_another_where_each_of_its_numbers_is, floats_between_two_keep_to_others_where_each_does, a_bound_over_a_union_is_asked_of_each_branch, a_meet_of_refinements_of_one_base_is_one_refinement, none_under_a_constraint_is_empty, test_a_bound_and_a_step_read_what_a_value_of_a_subclass_holds, a_bound_empties_the_kinds_its_operand_is_not_asked_of, a_meet_of_unions_is_read_at_a_plain_value_of_one_kind, a_meet_of_unions_of_scalars_answers_as_its_plain_values_do, a_list_of_a_meet_of_bounds_is_read_as_the_walk_reads_it, a_rule_over_a_container_is_asked_once_by_a_refused_union, two_datetimes_are_ordered_where_every_zone_orders_them_alike, two_operands_each_past_the_other_are_not_ordered, test_two_bounds_a_clock_change_parts_are_not_compared, test_a_proof_between_two_dated_bounds_holds_of_every_zones_values, test_two_bounds_two_days_apart_are_compared_whatever_the_zones, test_two_bounds_each_past_the_other_are_not_compared, a_class_under_bounds_is_refuted_by_the_value_a_bound_gives, a_bound_gives_a_value_of_a_class_where_one_is_next_to_it, test_a_class_under_bounds_is_refuted_by_the_value_a_bound_gives, test_a_relation_of_bounded_days_is_the_one_of_their_days

## Decision procedures, for widening the decided fragment

**Gesbert, Genevès & Layaïda, "A Logical Approach to Deciding Semantic
Subtyping".** **[PLANNED: the-exact-decision]** — and planned means unstarted. The paper translates
the relation into a tree logic and decides satisfiability there, which is a
*replacement* for `decision.rs` rather than a widening of it, so nothing in the
tree is a partial version of it. What the citation buys is the knowledge
that the relation is decidable in EXPTIME, and that is a statement about the
relation rather than a budget an implementation can be held to.

**A goal memo is not the missing piece on the workloads' shapes.**
Interning is in the tree — `crates/valgebra-core/src/ir/intern.rs` shares the
nodes of two schemas built alike — and it is the identity a table over goals
would need for its key, which is why it reads as half of one. The goals a query
*repeats* are **counted** rather than argued: `decision::goal_tests` records
each goal where the recursion is asked it, which is past the caches that answer
a repeat without asking, and reports how many asks were of a pair already asked.

Over the shapes of the `--decision`, `--decision-refute`, `--decision-repeat` and
`--decision-matrix` workloads of `scripts/perf_gate.py`, and over a record of
thirty-two fields sharing one inner schema, the count is **zero**: the trail absorbs
recursion and the per-rule caches absorb the shape where one goal is asked once per
field ([the budget, and what exhausting it means](decision.md#the-budget-and-what-exhausting-it-means)).
What repeats is a family whose levels each reach the next twice, and a question past
its first steps holds its answers for those (`decision/held.rs`). So the interning
earns its place for what it does — one handle per structurally equal subtree, so a
lowering and the per-rule caches do not repeat themselves over a copy, and a
pointer-identity short-circuit on the trail's comparisons.

**The descriptor**, the representation the two Castagna papers above give and
Elixir's `Module.Types.Descr` implements -- a record mapping each kind of atom
to its representation, the operations run kind by kind and a negation saturating
the other kinds [CD24, §7.1], so that a relation is the emptiness of one
combination [FCB08, §4.1] -- is **[LOAD-BEARING: the-descriptor]** in
`crates/valgebra-core/src/descr/`.

Where the procedure in `decision.rs` reads a
schema's syntax and applies inclusion rules, the descriptor gives the *set* a
representation closed under union, intersection and complement, so a relation is
decided by emptiness of one combination rather than by whether a rule matched the
shape a caller wrote.

That last clause is the claim, and it is a claim about the **verdict** rather
than about the values: two spellings of one set admit the same values whatever
either decides, so a law read against membership holds of a pair where one
spelling answers and the other declines. `a ∧ ¬(b ∨ c)` against `a ∧ ¬b ∧ ¬c`
is the pair, De Morgan is why they are one set, and the tests below read what a
caller is told rather than what a value is.

IMPLEMENTED-BY: descr/mod.rs, descr/mod.rs::Component::top, kind.rs, descr/mod.rs::Descr::complement, descr/mod.rs::Descr::zip, descr/values.rs::Values::covers

HELD-BY: the_lattice_laws_hold_of_the_descriptors, the_complement_laws_hold_of_the_descriptors, emptiness_agrees_with_the_values, laws.rs::the_verdict_is_stable_under_de_morgan, descr/maps/tests.rs::the_verdict_is_stable_under_de_morgan, the_descriptor_and_the_procedure_never_contradict_each_other, a_meet_with_a_negated_union_answers_as_the_spelled_out_meet, test_the_verdict_is_stable_under_de_morgan, descr/maps/tests.rs::a_complement_is_expanded_only_where_it_is_one_product, descr/records/tests.rs::a_complement_is_expanded_only_where_it_is_one_product, descr/sets/tests.rs::a_complement_is_expanded_only_where_it_is_one_product, a_meet_against_a_negated_side_removes_one_line_at_a_time

It is built beside the structural procedure and is the second decider a caller
reaches: the rules answer first and this answers where they decline
([the decision page](decision.md)). Every kind carries a representation that
separates its values — `Component::top` in
[descr/mod.rs](../../crates/valgebra-core/src/descr/mod.rs) is the one place
that says which, and it is the sentence to read rather than this one. `Coarse`,
the all-or-nothing component, stands in two places: `NoneType`, where a kind
with one value makes it exact, and the kindless slot (`KINDLESS`), whose values
carry no structure it separates, so the classes and attributes do the work. What
the descriptor cannot hold is a *cycle*, which is why a recursive schema is
lowered by unfolding once and belongs to the rules; and anything past the three
bounds a build is held to. Two properties hold of it that the structural IR does
not have. Emptiness over the fragment it covers is a decision rather than a
conservative answer, with a third verdict, `Unknown`, where an atom is not a set
or where a build ran out of its allowance before the question could be answered.
**[LOAD-BEARING: the-second-decider]** — the third verdict is what lets a
bounded procedure stay *sound*: a negated form has to be expanded before its
emptiness can be read, and past the allowance there is no union left to read.
Either decision there would stand on nothing, and the one a caller may act on is
the proof of emptiness, so answering that one wrongly is the expensive
direction.

HELD-BY: a_starved_verdict_is_the_third_answer_or_the_decided_one, a_negated_set_the_allowance_cannot_expand_declines,
a_negated_union_of_lines_the_allowance_cannot_expand_declines,
a_covering_question_the_allowance_cannot_settle_answers_neither_way

And equality is semantic: the scalar components and the word automata compare as
sets, so admitting the same values *is* being equal there — the integer set by
lifting two tables to the period they share, since its spelling is not canonical
and its *order* reads the spelling (`descr/integers.rs`). The set, record and
sequence components are not canonical either way, and equality on them is
emptiness of both differences — which is the same question, asked twice.

## Automata over an algebra of letters

**D'Antoni & Veanes, "Minimization of Symbolic Automata" (POPL 2014).** A
symbolic automaton reads its letters through the predicates of an effective
Boolean algebra rather than one at a time from a finite alphabet [DV14, §2]; a
minimal one is unique up to renaming its states and the equivalence of its
predicates [DV14, Thm. 1], and Hopcroft's partition refinement lifts to it
[DV14, Fig. 3]. Both automata of the descriptor are this construction. The word
automaton's letters are bytes in classes no state separates, which stand in for
the minterms the figure computes [DV14, Prop. 1]. The sequence automaton's
letters are descriptors: an edge carries a guard, and what the guards leave over
is an *else* edge, since a descriptor naming its own universe would have to
build itself. **[LOAD-BEARING: one-language-one-table]** — the operations are
the classical construction [HVP05, §4.1], where a complement flips the accepting
states of a complete table, an intersection is a product, and emptiness is a
walk to an accepting state. Minimizing merges the states of the equivalence of
[DV14, Def. 3], which gives a minimal table [DV14, Thm. 2], and a cut reads the
transitions backwards by class, as the figure reads them by minterm [DV14, §4].
`equivalent_states` in `descr/regular.rs` is the figure at its lines 5 to 15 --
from the initial partition [DV14, Fig. 3, l. 2], the predecessors of a splitter
marked [DV14, Fig. 3, l. 8] and each block they cut split [DV14, Fig. 3, l. 9-10],
a queued block replaced by both parts [DV14, Fig. 3, l. 14] and an unqueued one
by its smaller part [DV14, Fig. 3, l. 15], the tie-break included -- with four
differences that move no partition: line 3 queues both initial blocks, which the
paper asks only of a partial automaton [DV14, §8] and which costs a complete one
a splitter; line 4 reads the byte classes for the minterms; the loop is bounded by
a pop per state; and the start block is renumbered first. The canonical
numbering then removes the renaming, so two spellings of one word language have
one table. The table of a list of words, an acyclic automaton, is minimized as it is
built, in linear time [DV14, §8].

IMPLEMENTED-BY: descr/automaton.rs::reaches, descr/automaton.rs::canonical_order, descr/regular.rs, descr/regular.rs::Dfa::is_empty, descr/regular.rs::Dfa::word, descr/regular.rs::Dfa::of_words, descr/regular.rs::Dfa::complement, descr/regular.rs::Dfa::product, descr/regular.rs::Dfa::minimal, descr/regular.rs::Dfa::merge_equivalent, descr/regular.rs::Dfa::equivalent_states, descr/regular.rs::Dfa::coarsen, descr/regular.rs::Dfa::renumber, descr/regular.rs::refine_alphabets, descr/regular.rs::Predecessors::of, descr/regular.rs::Predecessors::leading_to, descr/regular.rs::Partition::by_acceptance, descr/regular.rs::Partition::mark, descr/regular.rs::Partition::cut_marked, descr/regular.rs::RegularSet::determinize, descr/regular.rs::RegularSet::intersect, descr/symbolic.rs, descr/symbolic.rs::Guard, descr/symbolic.rs::SymbolicDfa, descr/symbolic.rs::SymbolicDfa::chain, descr/symbolic.rs::SymbolicDfa::emptiness, descr/symbolic.rs::SymbolicDfa::accepts_under, descr/symbolic.rs::SymbolicDfa::complement, descr/symbolic.rs::SymbolicDfa::intersect, descr/symbolic.rs::SymbolicDfa::product, descr/symbolic.rs::SymbolicDfa::merge_targets, descr/symbolic.rs::SymbolicDfa::sorted, descr/symbolic.rs::partition, descr/symbolic.rs::taken_by, descr/regular.rs::Dfa::wtf8, descr/regular.rs::RegularSet, descr/regular.rs::Dfa::dead_state

HELD-BY: a_table_of_words_is_the_join_of_each, the_halves_cut_where_the_rounds_do, a_cut_moves_the_smaller_part, a_cut_of_a_queued_block_queues_both_parts, two_spellings_of_one_language_are_one_set, being_equal_is_holding_the_same_language, a_complement_is_already_minimal

**A length names a word without its own table.** The words a pattern matches
between two lengths are its language met with one that counts, whose table has a
few states a character and fits none past some hundreds of them. The pattern's own
table says where such a word is: its shortest path to acceptance is one, its longest
another, and where its lengths grow without end one is in any stretch of as many
lengths as the table has states. Take the word of the fewest bytes among those of `n`
characters or more. Were it `n` and the `s` states of the table long, its path would
pass one state twice in its first `s` bytes, and less the cycle between the two,
which leaves a path from the start to acceptance [To09, §2], would be a word of
fewer bytes and still of `n` characters or more. So its length is below `n + s`. One
cycle is deleted and no second, since the cycles of a path are not free of one
another, which is the error that paper repairs in an earlier proof. The stretch is
enough and not needed: `(aaa)+` has a word of twelve letters and none of eleven. Bounds
that admit fewer lengths are read a length at a time: the states the words of `n`
characters lead to decide the ones of `n + 1`, which is the table determinized over
lengths alone, so states met again repeat every length since, and the set of lengths is a
union of arithmetic progressions [To09, §1]. The walk skips whole periods up to the least
length asked for. That determinization is exponential in the states at the worst, its
period the least common multiple of the cycles', so the walk declines past `LENGTH_STEPS`;
the union of progressions of [To09, Thm. 1], whose periods are at most the states, has no
such case and is not built. **[LOAD-BEARING: a-long-word-passes-a-state-twice]**

IMPLEMENTED-BY: descr/regular.rs::RegularSet::a_word_of_length, descr/regular.rs::Dfa::a_word_in

HELD-BY: a_word_of_a_length_is_found_by_the_states_of_its_table, a_word_between_two_lengths_is_one_the_pattern_matches, a_word_under_lengths_breaks_a_constraint_at_any_length, words_under_lengths_keep_to_a_constraint_at_any_length, a_pattern_beside_a_length_past_the_sets_is_related

**The sequence table names a language up to its guards.** Moore's algorithm
over a symbolic alphabet is a fixpoint over pairs of states, which tells two
apart where moves into a pair already told apart carry guards whose meet is
satisfiable [DV14, §3], and reaches the minimal table [DV14, Thm. 2], one per
language up to renaming and the equivalence of predicates [DV14, Thm. 1]. The
sequence automaton refines in Moore's rounds instead, toward the equivalence of
[DV14, Def. 3], telling a round's states apart by a signature of the blocks
their joined guards lead to -- a device of this tree's, not the paper's -- and
compares the joined guards by equality, which is finer than their sets, so two
states no sequence tells apart may stay apart. Its table names a language only
up to that, and the cost is that sequence equality is the emptiness of both
differences rather than a comparison of two tables. It does not read its
transitions backwards, which over guards needs the minterms, the minimization
of [DV14, Fig. 4], or the pair fixpoint above, which asks only that a meet of two
guards be satisfiable. **[DEVIATION: the-sequence-table-names-a-language-up-to-its-guards]**

IMPLEMENTED-BY: descr/automaton.rs, descr/automaton.rs::refine, descr/symbolic.rs::SymbolicDfa::minimal, descr/symbolic.rs::SymbolicDfa::merge_equivalent, descr/symbolic.rs::SymbolicDfa::signature, descr/symbolic.rs::SymbolicDfa::renumber

HELD-BY: a_complement_of_a_sequence_language_is_already_minimal, the_rounds_from_the_distances_end_where_the_rounds_from_one_block_do

## The integers, a residue at a time

**A set of integers that repeats is an interval set per residue.** For a period
`m` every integer is `r + m*k` for exactly one residue `r` in `0..m` and one `k`
[Alu21, Thm. 1.3]. So a set of integers is one set of `k` per residue, and a
union, an intersection and a complement are each taken a residue at a time,
where finite unions of intervals are closed under all three. The class of `r`
modulo `m` is the classes of `r + m*j` modulo `t*m`, for `j` in `0..t`, and
`r + m*k` falls in the one where `k = j + t*k'`. That map increases, so an
interval's preimage is an interval and reading a set at a longer period is
exact. Two periods then meet at any common multiple, and each of those is a
multiple of the least [Alu21, §5.6, p. 95]. These are the sets one variable of
Presburger arithmetic defines, held as intervals rather than as an automaton.
The closure is proved here and not cited: the work above states the two facts it
stands on, and the theorem for semilinear sets is stated over the integers that
are not negative. **[LOAD-BEARING: a-repeating-set-is-an-interval-set-a-residue]**

IMPLEMENTED-BY: descr/integers.rs, descr/integers.rs::IntSet::table_at, descr/integers.rs::lcm

HELD-BY: descr/integers/tests.rs::the_lattice_laws_hold_of_the_integers, descr/integers/tests.rs::the_complement_laws_hold_of_the_integers, a_table_at_a_multiple_period_holds_the_same_integers, the_periods_meet_at_their_least_common_multiple

**A set of numbers is one sorted list.** The integers of a class and the floats of a set are
each a sorted list of disjoint intervals, the form [LN26, §6.1] gives a component of intervals,
the floats in the order of IEEE 754. So the numbers of a union of constants are sorted into one
list, once, and the constants a meet leaves out are the complement of one, a meet of complements
being the complement of the union [FCB08, Lem. 6.2]. Two lists are met in one pass over both: the
interval that ends first meets no later one of the other, and each two of what is shared stand
apart by a gap of one list, so what the pass leaves is in form. The search for a value outside a
set reads the numbers its goals leave as one such list and looks a candidate up in it, and the
walk looks a value's number up in the list a union of ranges is. The pass is
proved here and not cited, the work giving the form alone.
**[LOAD-BEARING: numbers-are-one-sorted-list]**

IMPLEMENTED-BY: descr/interval.rs::IntervalSet::intersect, descr/floats.rs::shared_spans, descr/lower.rs::a_union_of_constants, descr/lower.rs::a_meet_leaving_constants_out, valgebra-py/src/difference/numbers.rs, valgebra-py/src/check/index.rs::Leaf::gathered

HELD-BY: descr/interval/tests.rs::a_set_of_points_is_the_join_of_each, descr/floats/tests.rs::a_set_of_points_is_the_join_of_each, a_union_of_constants_is_the_join_of_each, a_union_of_constants_spends_by_what_it_reads, a_meet_leaving_constants_out_is_the_meet_of_each, a_number_is_left_where_each_goal_leaves_it, the_numbers_a_list_leaves_out_are_not_walked, a_goal_a_range_says_is_read_once, test_a_range_is_told_from_the_numbers_of_a_list, a_union_of_ranges_is_one_sorted_list

**A multiple is found through the greatest common divisor.** `a*t` and `c` agree
modulo `m` for some `t` exactly where `gcd(a, m)` divides `c`, since the divisor
is a combination of the two [Alu21, Thm. 1.8] and divides every other. Divided by
it, `a` has an inverse modulo what is left of `m` [Alu21, Prop. 2.16], which names
the one class of `t`: that is the next float of a residue in a stretch of equally
spaced floats. And `k*s` is a multiple of `d` exactly where `d / gcd(s, d)`
divides `k`, being prime to `s / gcd(s, d)` [Alu21, Cor. 1.11], which is how a
range of multiples is refuted below another step.
**[LOAD-BEARING: a-multiple-is-found-through-the-gcd]**

IMPLEMENTED-BY: descr/floats.rs::in_stretch, descr/floats.rs::inverse, decision/constraints.rs::Multiples::one_outside

HELD-BY: an_inverse_is_the_inverse, a_class_search_is_the_floats_a_walk_finds, a_step_is_refuted_where_one_of_its_multiples_is_outside, a_number_refinement_is_below_another_where_each_of_its_numbers_is, floats_between_two_keep_to_others_where_each_does

**The multiples two steps of the floats share are one step's.** A finite float is an
integer times a power of two, so two of them are integers times one such power, and
their common multiples are the multiples of the least [Alu21, §5.6, p. 95], which `%` names
through Euclid without rounding. The least one is a float or no common multiple but zero is:
a float past it holds its odd part, which 53 bits do not, or lies past the largest. The floats
from one power of two to the next are the multiples of a power of two themselves, so the ones a
step divides there are again one step's, and the nearest to a bound is found by a remainder.
The arithmetic is proved here and not cited: the work states it of the integers.
**[LOAD-BEARING: the-multiples-two-float-steps-share-are-one-steps]**

IMPLEMENTED-BY: descr/floats.rs::common_step, decision/constraints.rs::Multiples, descr/floats.rs::least_multiple_from, descr/floats.rs::greatest_multiple_to

HELD-BY: two_steps_of_the_floats_have_one_in_common, the_multiples_beside_a_point_are_the_nearest, the_greatest_multiple_is_sought_past_a_power_of_two

## One representation with no paper here

The page's contract is that a citation names a line that exists because of it.
One component of the descriptor ships and has **no row above**, and saying so is
what keeps the rest of the page readable as a complete account rather than a
selective one. It is no unbuilt idea -- it is code, with a test suite, in the
file named -- and it carries the construction the literature would attribute it
to, written here as a description rather than as a citation because no work on
the shelf states it:

| where | the construction | the work it belongs to |
|---|---|---|
| `crates/valgebra-core/src/descr/floats.rs` | closed intervals of floats with `nan` held apart in a bit of its own, an open end written as the neighboring float and `-0.0` read as `0.0`, and once a step touches a set, one list of intervals per residue class of the whole floats beside the floats no step holds, the next float of a class found by solving a congruence in each stretch of equally spaced floats | the order of IEEE 754 doubles, which are discrete: a union of closed intervals is the integers' representation, and the residues are theirs over the whole floats, which run out |

**Why it is described and not cited.** A citation here is held to the rule the
rest of the page is: the theorem was read, and matched to what the code does. No
work on the shelf states this construction, so a row above would be an
attribution from memory -- which is the failure mode this page exists to avoid,
in a politer form than quoting a theorem number a secondary source reported. The
reading that can be done here has been: the description above is against the code.

The consequence worth stating: **the float component is the part of this design
least anchored in a read source.** It is held by its own test module and by the
completeness ledger rather than by a theorem, which is a weaker guarantee than
the rest of the page offers and is the honest place to start looking if it is
wrong.

## Property-based testing

**Claessen & Hughes, QuickCheck (2000)**, and the modern shrinking work behind
hypothesis and proptest. **[LOAD-BEARING: property-testing]** — every algebra law is proved against
membership by a property suite rather than asserted
([the testing page](testing.md)).

SOURCE: §13.8 "**Property-based testing.**"; §9 "Hypothesis adds integrated test-case shrinking"

HELD-BY: test_de_morgan, laws.rs::the_lattice_laws_hold_of_the_sets, laws.rs::construction_preserves_membership_over_values,
a_set_line_is_read_as_python_holds_its_members

**Chen, Cheung & Yiu, "Metamorphic Testing: A New Approach for Generating Next
Test Cases" (1998)**, and **Chen et al., "Metamorphic Testing: A Review of
Challenges and Opportunities" (2018).** Derive a test case from one that passed
and check a relation between the two outputs; neither run needs an oracle.
**[LOAD-BEARING: metamorphic-testing]** — the JSON path against the object path, fast mode against
explain mode, a value sharing a sub-object against its copy, and a recursion holding a function
against the one holding the bound it stands for. Each relates a source run to a follow-up run, which
is what makes them metamorphic relations rather than invariants that happen to hold.

SOURCE: §13.8 "**Metamorphic testing.**"

HELD-BY: test_json_walk_matches_the_object_walk, test_is_valid_agrees_with_validate, test_each_key_of_a_document_is_read_as_its_own_value, test_a_shared_value_answers_as_its_copy_past_the_bounds, test_a_definition_holding_a_function_is_the_one_holding_its_set

The two are cited for different things. The 1998 report states the approach;
neither "metamorphic relation" nor "necessary property" occurs in it. The
**criterion** is the 2018 review's: an MR relates multiple inputs and their
outputs, so a necessary property of a single input is not one — the review's
example is that `-1 ≤ sin(x) ≤ 1` is necessary and is not an MR. Cite the review
for the criterion.

The review also bounds what `docs/explanation/soundness.md` may rest on these suites: MRs
are *necessary* properties, so even a complete set of them "might still not be
equivalent to a test oracle". That page's trust base records it.

## The results, row by row, and what holds each

The rows above cite a paper at the line it explains. The rows here are the
*results* the design rests on, stated as a sentence a test can be false against,
one per result -- the ledger the page above is an index to. A result that is
also a citation above is not repeated; what is here is every result, obligation
and deviation that has a test of its own or is owed one.

### Results

**Subtyping is inclusion, in both directions.** `t1 <= t2` holds exactly when
every value of `t1` is a value of `t2`, and `is_equivalent` is both directions
[Cas24, Def. 4].
A proof from either decider admits no counterexample the walk can find, and a
refutation from either stands on a value the walk refuses, over the structural
fragment, over maps keyed by every hashable kind, and over a recursive pair alike.
A value is one the interpreter builds, so a witness named by its length is at
most the length every container reaches. **[LOAD-BEARING: subtyping-is-inclusion]**

SOURCE: §13.0 "**Subtyping, defined.** UIN Definition 4"

IMPLEMENTED-BY: decision.rs::Schema::equivalence_relation, decision.rs::Schema::is_subtype_of, decision.rs::Schema::is_equivalent

HELD-BY: a_meet_read_empty_at_the_root_bounds_the_relation, a_pair_only_the_further_asking_relates_is_equivalent_by_its_two_inclusions, subtyping_is_sound_over_the_structural_fragment, a_refutation_is_a_value, a_length_bound_at_a_position_is_probed_one_past_it, a_length_bound_over_a_map_is_probed_one_past_it, a_length_bound_met_with_a_kind_is_grown_in_that_kind, a_length_bound_on_a_set_s_element_is_probed_one_past_it, a_length_bound_on_a_record_s_field_is_probed_one_past_it, a_refutation_stands_on_a_length_every_interpreter_builds, a_map_relation_stands_on_a_dict, a_proof_over_a_fixpoint_has_no_witness_against_it, test_no_proof_is_refuted_by_a_value, test_a_claimed_refutation_stands_on_a_value, a_meet_below_nothing_is_asked_as_the_relation_it_is, a_schema_at_its_kinds_bounds_the_set, test_a_pair_and_its_difference_are_one_question, test_a_predicate_and_its_complement_stay_open

**A cut reference proves, and refutes past the kinds it reaches.** The
descriptor decides `a <= b` by
lowering the difference, `a ∧ ¬b = ∅` [FCB08, §4.1], and a recursive reference
is cut to a bound: the top
where the schema is used positively, the bottom under a complement, which is the
finite approximation of a recursive type at the depth of the cut [AC93, §3.4].
The widened difference contains the real one, so its emptiness proves the
inclusion and its inhabitance proves nothing at a kind a cut reaches. A cut
beneath a constructor reaches that constructor's kind alone, the difference
being read a kind at a time [FCB08, §6.2, (4)], so a value it holds at any other
kind is a value of the real difference and refutes; a cut beneath no
constructor reaches every kind, and so does a cut beneath an attribute record,
whatever constructor stands between the two, the record holding values of every
kind. Read the other way round, with the subject cut to the bottom and the
supertype to the top, a recursive type lies below the type it cuts [AC93, §3.4],
so that difference lies inside the real one: a value it holds refutes at every
kind, and its emptiness proves nothing. It does so through any number of
unfoldings before the cut, every value being a finite tree [FCB08, §4.3], so a
subject narrowed twice refutes as a subject narrowed once does. A conjunct at the top that the lowering
refuses -- a meet's member, a refinement's constraint -- is left out the same
way, a meet being below each of its members [FCB08, Def. 4.1], so emptiness is
monotone in a meet's members. A goal the rules decline inside a pair is read
the same way where a connective tops it, the cut proving the goal as it proves
a pair. **[LOAD-BEARING: a-cut-reference-proves]**

SOURCE: §13.1 "**The polarity cut is one-directional.**"

IMPLEMENTED-BY: decision.rs::Schema::descriptor_contained_in, decision.rs::Schema::a_goal_declined, decision.rs::Schema::refuted_narrowed, decision.rs::Schema::refuted_narrowed_deeper, ir/transform.rs::Polarity::flipped, ir/transform.rs::Schema::unfolded, descr/lower.rs::read_widened, descr/lower.rs::parts_a_cut_reaches, descr/mod.rs::Descr::holds_a_value_outside, ir/transform.rs::Polarity

HELD-BY: an_inhabited_difference_over_a_cut_reference_refutes_only_past_the_cut, a_goal_the_rules_decline_beside_a_fixpoint_is_proved_by_the_sets, test_records_met_over_a_guarded_fixpoint_are_related_as_one_record, an_unfolding_that_shares_its_bodies_is_the_one_that_copies_them, a_cut_reaches_the_kind_of_the_constructor_above_it, a_cut_beneath_an_attribute_record_reaches_every_part, a_refutation_beneath_an_attribute_record_is_a_value_of_its_field, test_a_cut_beneath_an_attribute_record_refutes_no_value, a_narrowed_difference_lies_inside_the_real_one, a_refutation_by_the_narrowed_reading_is_a_value, a_value_no_cut_reaches_refutes_without_a_second_reading, a_value_of_the_narrowed_difference_refutes_at_a_kind_a_cut_reaches, test_a_value_below_every_cut_refutes_at_any_kind, a_value_of_no_kind_refutes_past_a_cut, test_a_value_of_a_kind_no_cut_reaches_refutes_a_fixpoint, a_cut_reference_widens_the_subject_and_narrows_the_other, a_meet_with_a_recursive_schema_is_decided_by_one_unfolding, a_meet_is_proved_empty_beside_a_conjunct_the_lowering_refuses, a_reference_above_is_unfolded_for_the_sets, a_meet_stays_empty_beside_a_member_no_lowering_reads, test_a_meet_stays_empty_beside_a_member_no_lowering_reads, test_a_meet_of_patterns_is_empty_beside_a_predicate, a_member_past_the_depth_is_left_out_whatever_it_holds, a_member_whose_key_is_its_deepest_node_is_kept, a_thinned_reading_that_can_only_be_inhabited_is_built_where_it_answers, a_thinned_reading_the_rules_find_a_value_of_is_not_built, a_meet_holding_a_deep_scalar_is_read_first_without_it, a_deep_scalar_is_built_whole_where_the_caller_can_read_it, a_recursive_subject_is_narrowed_twice_where_once_finds_no_value, test_a_recursive_set_is_refuted_on_a_value_two_unfoldings_down, records_met_over_a_fixpoint_are_related_as_their_one_record

**Kinds decompose emptiness.** Positives of two kinds that share no value make a
clause empty outright [FCB08, (5)] -- every pair but `bool` and `int`, a
deviation below -- negatives of another kind are dropped, and each kind is then
an independent question [FCB08, §6.2, (4)] -- which is what lets every kind carry its
own representation and the whole be a product over them. `Kind` is the one
partition both deciders read; `Region` is derived from it, never maintained
beside it, and a scalar atom's region is the set of constants its basic type
denotes [FCB08, §4.2]. The walk that reads the kinds a set may hold reads them as cells of
one partition, `int`'s the integers that are no boolean, so a member of a union none of the
members beside it shares a cell with adds nothing to their meet (`cells`). What it reads of
a combination is a function of the node alone, so a node named again is read once, as the
emptiness of one resting on no assumption is kept [LN26, §5.1] (`KindWalk::once`). A meet shares no value with what one of its members
shares none with, being below each [FCB08, Def. 4.1], so a meet a union holds
as a branch is read by its kinds too, and a guard in a union in a meet, the
complement of a container of anything, is dropped beside a member of the
container's kind alone, the meet being the same set: the guard holds no value of
that kind, the container holding every one [FCB08, Def. 4.1]. And a kind is a value: a subject that
holds every value of a kind the supertype holds none of is outside it, each
kind being its own question [FCB08, §6.2, (4)] and inhabited. A meet of unions
is grouped by the type of its values, each conjunct split by the types it admits
[ABC+22, §5.3], so it holds a value where one group does, and a group of one
scalar kind is one refinement of it, read with no union distributed. And a pair the rules
decline is asked without the sets that hold no kind of the subject's: a part of one kind is
read by the atoms of that kind alone [FCB08, (5)], so `s ⊆ t ∪ u` is `s ⊆ t` where `s` and
`u` share no kind (`without_the_kinds_apart`), and `s ∧ ¬u` is empty where `s` is
(`without_the_kinds_it_misses`). Each such set is one more for a reading past the rules to
take in turn, and a pair of records beside 400 integers is answered as the records alone are.
Last, a kind is read whole: `t` lies inside the set that reads each of its containers as
every value of its kind and each refinement as its base, so a value of `s` outside that one
is outside `t`, and the difference so read holds it at a kind of its own
[FCB08, §6.2, (4)] (`outside_by_its_kinds`). The walk of a value reads a definition so
where the value has no parts: a union, a meet and a complement hold of one type what the
same operation of their parts at that type holds [FCB08, Def. 4.1], so a body whose parts
are types tells such a value by its own (`check/memo.rs`, `Read`).
**[LOAD-BEARING: kinds-decompose-emptiness]**

SOURCE: §13.1 "positives of mixed kind make a clause empty outright"

IMPLEMENTED-BY: decision.rs::Schema::is_below_as_it_is_written, decision/emptiness.rs::Schema::region_of_an_inhabited_leaf, decision/emptiness.rs::a_meet_left_open, valgebra-py/src/check/memo.rs::Read, decision/readings.rs::Schema::without_the_kinds_apart, decision/readings.rs::Schema::of_kinds, decision.rs::has_disjoint_pair, decision/readings.rs::Schema::disjoint_with, decision/readings.rs::Schema::meet_disjoint_with, decision/readings.rs::Schema::spills_a_kind, decision/readings.rs::Schema::misses_a_kind, decision/readings.rs::Schema::kinds_held_whole, decision/readings.rs::Schema::kinds_possibly_held, decision/readings.rs::Schema::atom_region, decision/emptiness.rs::intersection_verdict, decision/products.rs::seq_splits_across_union, descr/mod.rs::Descr::leave_out, descr/mod.rs::Descr::within, descr/mod.rs::Descr::emptiness, decision/readings.rs::spills_a_kind_into, descr/mod.rs::Descr::minus, descr/mod.rs::<Arc as Guard>::leaves, decision/readings.rs::Schema::a_guard_apart_from, decision/readings.rs::Schema::kinds_a_guard_holds, decision/readings.rs::Schema::a_plain_value_of_one_kind, decision/readings.rs::kept_of, decision/readings.rs::constraints_on_a_plain_value, decision.rs::Schema::union_complement_is_empty, decision/readings.rs::Schema::misses_a_kind, decision.rs::Schema::outside_by_its_kinds, decision.rs::Schema::asked_without_the_kinds_apart, ir/transform.rs::Schema::at_its_kinds, decision/readings.rs::cells, decision/readings.rs::Schema::kinds_possibly_shared, decision/readings.rs::KindWalk::once, decision/emptiness.rs::meet_through_a_reference

HELD-BY: a_complement_is_told_apart_from_the_empty_alone, a_body_tells_a_scalar_by_its_type_where_no_part_takes_the_value, test_a_scalar_a_definition_reads_is_read_as_its_body_reads_it, a_set_is_below_one_of_another_kind_as_it_is_below_the_empty_one, a_branch_of_another_kind_changes_no_answer, a_set_of_other_kinds_is_read_as_the_empty_one, test_a_branch_of_another_kind_changes_no_answer, a_part_beside_many_sets_of_another_kind_is_read_as_beside_one, the_same_shape_under_two_kinds_does_not_meet, a_kind_read_whole_or_absent_agrees_with_membership, every_kind_has_exactly_one_component, every_kind_lands_in_the_partition_and_the_scalars_land_apart, a_kind_is_an_independent_question, a_meet_is_disjoint_from_what_one_of_its_members_is, a_pair_read_disjoint_shares_no_value, test_a_meet_with_a_union_of_guarded_patterns_is_empty, a_difference_is_the_meet_with_the_complement, what_a_set_leaves_is_what_its_complement_holds, a_branch_of_a_kind_no_member_holds_is_dropped_from_the_meet, a_guard_holds_no_value_of_the_container_of_anything_it_complements, test_a_guard_beside_a_member_of_the_kind_it_complements_is_its_branch, a_meet_of_unions_is_read_at_a_plain_value_of_one_kind, a_meet_of_unions_of_scalars_answers_as_its_plain_values_do, a_union_short_of_a_kind_is_not_the_universe, a_set_is_read_at_its_kinds_where_it_is_widened, a_pair_is_refuted_by_the_kinds_of_its_containers, a_class_is_outside_what_the_sets_do_not_hold, a_constant_beside_a_set_of_another_kind_is_still_asked_of_the_code, a_level_named_again_is_read_for_its_kinds_once, a_union_and_a_meet_that_share_their_members_are_read_apart, the_integers_are_two_cells, a_set_misses_the_kinds_its_shape_leaves_out, a_tower_is_distributed_in_steps_its_levels_count, a_combination_of_few_nodes_is_read_at_each_naming, a_walk_keeps_no_reading_of_the_schema_it_was_asked_of, two_long_unions_are_apart_where_each_pair_of_branches_is

**A set type is a powerset, and a line of them is empty where one powerset
covers it.** `set[T]` and `frozenset[T]` denote the finite sets whose members
all lie in `T`. A meet of powersets is the powerset of the meet, and a meet of
powersets is inside a union of powersets exactly where the meet of their
elements is inside one of them, stated for the finite subsets a Python set is
[FCB08, Lem. 6.30], which with one of each reads `set[A] <= set[B]` exactly
where `A <= B`. So the set of nothing is inside every set, and a container nothing is a
member of holds the empty one of its kind alone, which every length bound admitting zero
keeps (`holds_none_but_the_empty`). A set outside another holds a member outside its element, as a
dict outside a mapping holds an entry outside it or lacks a key it requires
[Cas23, (21)], and a length that leaves room for that one refutes the refinement
where the base is refuted (`an_escape_fits_the_lengths`). A meet of sets under
lengths is asked as the one set of the elements' meet under them, and a meet of
mappings, one of them a record, or of records in a question's asking by leaves, as the
one of their pointwise meet [Cas23, (12)], a refinement being its base met with its bounds [JV20, §3.2]
(`a_meet_of_containers_as_one`).
The set representation reads the lemma a line at a time: a line
`P(T) ∧ ⋀ ¬P(Sⱼ)` is empty where some `Sⱼ` covers `T`. The converse is where
Python departs: `==` joins values the element keeps apart, `1` and `True` among
them, so the members a witness collects may be one, and a line is read
inhabited only where one member escapes every `Sⱼ` or the letter keeps one
member per `Sⱼ` apart (`Members::one_member_each` in `descr/sets.rs`).
A length asks for that many members `==` keeps apart, and Python's universe has them
wherever a class derives from the kind of one: its instances under an `==` of identity
share the first's storage and equal no other, so an element that reads a value by its
storage and holds one holds a set of every length (`holds_copies`). It is asked of a
meet's branches, a meet distributing over a union [FCB08, Def. 4.1], and of a reference's
body, a cycle back to it holding no finite value [LN26, §5.1].
**[LOAD-BEARING: a-set-is-a-powerset]**

IMPLEMENTED-BY: decision.rs::Schema::subtype_by_shape, decision/readings.rs::an_escape_fits_the_lengths, decision/readings.rs::a_meet_of_containers_as_one, decision/readings.rs::one_mapping, decision/readings.rs::one_record, decision/emptiness.rs::keys_beside, decision/copies.rs::holds_copies, decision/copies.rs::a_branch_holds_copies, decision/readings.rs::Schema::holds_none_but_the_empty, descr/sets.rs, descr/sets.rs::Line::emptiness, descr/sets.rs::Line::one_member_each, descr/sets.rs::Line::tidy, descr/sets.rs::<Line as Summand>::meet

HELD-BY: a_value_a_class_derives_from_has_copies_without_end, a_set_past_the_values_that_differ_is_filled_with_copies, test_a_set_of_any_length_is_found_on_one_value, test_a_length_of_a_set_is_answered_as_its_members_are, test_a_container_is_below_its_kind_cut_by_length, a_container_of_nothing_holds_the_empty_one_alone, test_a_container_of_nothing_is_the_empty_one, a_container_of_one_item_is_read_by_that_item, the_structural_inclusion_rules_decide_without_the_descriptor, a_set_under_lengths_is_outside_another_where_a_set_of_them_is, a_mapping_under_lengths_is_outside_another_where_an_entry_is, a_record_under_lengths_is_outside_another_where_a_dict_of_them_is, a_record_met_with_mappings_is_one_record, two_records_are_the_record_of_their_meet, a_meet_of_maps_beside_a_length_is_read_as_its_one_record, test_two_mappings_share_a_dict_each_reads_by_either_of_its_clauses, test_no_proof_over_a_meet_of_mappings_loses_a_dict_both_hold, a_mapping_under_lengths_answers_as_its_dicts_do, the_words_a_schema_narrows_the_strings_to_are_counted_apart, a_meet_of_sets_or_of_mappings_is_the_one_it_is_read_as, a_meet_of_containers_under_lengths_answers_as_its_values_do, a_meet_of_powersets_is_the_powerset_of_the_meet, a_line_is_empty_when_a_subtraction_covers_it, the_powerset_of_nothing_holds_the_empty_set, emptiness_agrees_with_the_sets, a_set_line_is_read_as_python_holds_its_members

**Two fixpoints, one procedure.** Emptiness reads a cycle back to a visiting
reference, or to a meet held open on its path, as uninhabited, as a node met
during its own traversal is [LN26, §5.1] -- the least fixpoint, no finite value
reaches it, the coinductive proof of emptiness [FCB08, Def. 6.9] read over
finite values --
and subtyping reads a cycle back to an assumed goal as proved -- the greatest.
The two are one procedure asked in two directions, and the unfolding is sound
in both. A goal the emptiness recursion asks while it resolves a reference reads
that reference at positive positions only, so its answer is about the schema
with those occurrences emptied, whose emptiness is the definition's: a value of
least height needs no value of the definition at a positive position below it.
A goal that drops a part of its supertype the subject shares no value with --
a branch, a component, a slot -- reads that part at a negative position, so
while a reference is being resolved it drops the part by kinds alone, which
read no reference. A
meet met again on its path is read as empty only where a constructor stands
between, so a union a meet distributes -- the meet being the union of the
meets each of its branches makes with the rest [FCB08, Def. 4.1] -- leaves no
copy of itself in a branch. **[LOAD-BEARING: two-fixpoints-one-procedure]**

SOURCE: §13.4 "**Mixed induction and coinduction.**"

IMPLEMENTED-BY: decision/emptiness.rs::inside_the_reference, decision/emptiness.rs, decision/emptiness.rs::Schema::empty_and_region_at, decision/emptiness.rs::meet_through_a_reference, decision/emptiness.rs::OpenMeet::open, decision/emptiness.rs::normal_form_within, decision.rs::Schema::shares_no_value_with_a_part_of_the_supertype

HELD-BY: detects_uninhabited_recursive_schemas, test_the_unfolding_is_sound_in_both_directions, decides_recursive_subtyping_coinductively, the_fixpoint_laws_hold_over_drawn_definitions, a_reference_being_resolved_refutes_nothing_that_holds, a_record_minus_records_inside_a_definition_asks_its_goals_there, a_proof_over_a_fixpoint_has_no_witness_against_it, an_emptiness_is_refused_by_every_boundary_value, a_meet_with_a_reference_is_its_definition_met_with_the_rest, a_meet_with_a_reference_answers_as_its_values_do, a_meet_holding_a_union_twice_is_proved_empty_only_where_it_is, a_union_met_twice_is_distributed_once, test_a_meet_of_guarded_records_is_decided_clause_by_clause, a_definition_being_resolved_drops_no_branch_of_the_supertype, a_part_of_the_supertype_is_told_apart_by_kinds_while_a_definition_is_resolved

**A clause is a region with its own default.** A keyed map is a quasi-K-step
function [Cas23, Def. 4.6], named labels and a default per key-type region
rather than one default for everything unnamed. A key falls in exactly one
region, the key types being parts the paper asks to be disjoint [Cas23, §4.4]
and a union of key types filling each part it covers [Cas23, fn. 15], and a
mapping constrains one region and leaves the others as the openness says. One
map is below another one region at a time [Cas23, Lem. 4.7]. A key schema
naming part of a kind is refused unless a regular language of `str` keys spells
it, the deviation below, overlapping domains being a theory of their
own [Cas23, §4.5], and the two finite parts, `None` and `bool`, are the ones the
proof of that lemma has no key to spare in [Cas23, App. C.1].
**[LOAD-BEARING: a-clause-is-a-region]**

SOURCE: §13.3 "**That is `Schema::KeyedMap` exactly**"

IMPLEMENTED-BY: decision/records.rs, decision/records.rs::clause_by_key, decision/records.rs::by_constants, decision/records.rs::parts_of, decision/records.rs::Labels::slot, descr/maps.rs, descr/maps.rs::key_slot, descr/maps.rs::finite_keys, descr/maps.rs::MapAtom::field, descr/maps.rs::MapAtom::emptiness, descr/maps.rs::MapAtom::meet, descr/lower.rs::map, descr/lower.rs::key_cover, valgebra-py/src/check/walk/record.rs::keyed_map_scan, valgebra-py/src/build.rs::checked_key, decision/records.rs::spelled_by, descr/maps.rs::MapAtom::absorbed

HELD-BY: every_key_falls_in_exactly_one_part, a_map_constrains_one_part_of_the_key_partition, test_heterogeneous_mapping_by_key_schema, a_clause_constrains_its_region_alone_over_drawn_dicts, test_a_key_narrowed_past_a_language_is_refused

**A sequence is a regular language, and the automaton over it is well formed.**
Regular expression types correspond to tree automata [HVP05, §1], and the
symbolic automaton that decides sequence inclusion [DV14, §2] has, at every
state, edges that are pairwise disjoint and cover the letters; a product meets
the guards of two edges and drops a meet that is empty [DV14, §1]; a complement
flips the accepting states and no value flips twice; the lattice laws hold of
the languages it denotes. A sequence of one item type is that item repeated any
number of times [HVP05, §2.1], so one outside another holds an item outside the
other's, and that item repeated refutes at every length but none. One outside each of
several holds an item outside each, and the sequence of those is in none of them.
A repetition is empty or an item and the repetition again [HVP05, §2.4], so a container
under length bounds is the union of itself at each length, and is below a union of its
kind exactly where it is at each. One branch holds a length whole where its item at every
index holds the subject's, the rule that relates two arrays [HSHP20, Fig. 10], and
several hold it between them as they hold the product of that many items.
**[LOAD-BEARING: a-sequence-is-a-language]**

SOURCE: §13.3 "**Sequences as regular expression types.**"

IMPLEMENTED-BY: descr/symbolic.rs, descr/symbolic.rs::SymbolicDfa::product, decision/readings.rs::an_escape_fits_the_lengths, decision/counted.rs, decision/counted.rs::Counted::holds_only_items_of

HELD-BY: test_a_container_is_below_its_kind_cut_by_length, a_container_is_below_what_holds_it_at_each_length, a_sequence_of_one_length_is_the_product_of_its_items, a_container_of_one_item_is_read_by_that_item, a_container_read_at_each_length_is_the_container, a_sequence_under_lengths_is_outside_another_where_a_sequence_of_them_is, test_a_list_of_either_is_outside_the_lists_of_each, the_lattice_laws_hold_of_the_sequences, the_complement_laws_hold_of_the_sequences, the_edges_leaving_a_state_cover_the_letters, an_accepting_state_behind_an_undecided_letter_is_unproved

**A guard whose emptiness is open leaves a sequence unproved.** An edge of the
sequence automaton is guarded by a descriptor, and a descriptor may answer neither
empty nor inhabited, as one carrying a class the core cannot enumerate the subclasses
of does. The language is then empty where no accepting state is reached through the
edges not proved dead, inhabited where one is reached through edges each proved to
hold a value, and neither where every way to one passes an open edge
[New26, Thm. 3.4]. The theorem reads the three off one shortest path over weighted
edges, which also gives a shortest run of proved edges. The tree asks for the answer
alone, so it walks the proved edges, and the open ones beside them only where that
reaches nothing [New26, Rem. 3.7]. Reading an edge as open where it is not costs a
proof and never turns one into the other [New26, §3.3], so an else edge whose set the
guards beside it refuse to build is read so. Each edge is read by itself: an open
guard and the else edge beside it hold every value between them, and where both lead
to an accepting state the language is inhabited and the answer is neither.
**[LOAD-BEARING: an-open-guard-leaves-a-sequence-unproved]**

IMPLEMENTED-BY: descr/symbolic.rs::Reach, descr/symbolic.rs::SymbolicDfa::emptiness, descr/symbolic.rs::SymbolicDfa::accepts_under

HELD-BY: an_accepting_state_behind_an_undecided_letter_is_unproved, an_open_letter_costs_a_proof_and_reverses_none, an_open_letter_beside_the_rest_is_unproved_though_one_holds_a_value, an_else_edge_whose_set_cannot_be_built_is_unproved

**`Any` is the top, spelled.** `typing.Any` builds the top with a spelling that
`repr` reads to print and the sharing table reads to keep the two apart, and no
law or relation reads, so every law and every relation sees one set and the complement laws hold of it however it is spelled.
**[LOAD-BEARING: any-is-the-top-spelled]**

HELD-BY: the_complement_laws_hold_of_the_top_however_it_is_spelled, no_relation_can_tell_the_two_spellings_apart

**Each kind's representation is closed under the three operations, and its top
denotes what the table says.** Union, intersection and complement stay inside
each kind's representation -- interval sets with a residue class per step for
integers, closed intervals of floats with `nan` held apart in a bit of its own and
a residue class per step over the whole ones, a minimal automaton per word kind, a
symbolic automaton for sequences, a union of lines for sets, labeled fields with a
default per key kind and a split of the `str` keys for dicts, a class lattice for
instances -- and the lattice laws hold of each against membership.
Each top is checked at the value that decides it: the ends of the integer
carrier, `nan`, the newline, the empty container. **[LOAD-BEARING: each-kind-is-closed]**

SOURCE: §14.5 "Each kind's representation should be closed under complement"

HELD-BY: descr/integers/tests.rs::the_lattice_laws_hold_of_the_integers, the_lattice_laws_hold_of_the_floats, the_lattice_laws_hold_of_the_languages, the_lattice_laws_hold_of_the_sequences, descr/sets/tests.rs::the_lattice_laws_hold_of_the_sets, the_lattice_laws_hold_of_the_dicts, the_lattice_laws_hold_of_the_objects, the_lattice_laws_hold_of_the_values, the_complement_laws_hold_of_the_values, an_emptiness_is_refused_by_every_boundary_value, the_universe_separates_a_pair_inside_a_shape, the_universe_separates_a_pair_inside_a_position, the_universe_separates_a_pair_at_the_tail_of_a_position, the_universe_separates_a_pair_at_a_key_of_a_position, the_universe_separates_a_pair_spelled_through_a_wrapper, a_length_bound_over_a_record_is_separated_by_a_mapping_it_admits, a_length_bound_over_the_top_is_separated_by_a_record_of_its_own, a_length_bound_at_a_position_is_separated_by_a_set_of_its_own, a_union_of_length_bounds_is_separated_by_a_length_no_branch_admits, test_each_kinds_top_is_decided_at_the_value_that_decides_it, test_a_hashable_subclass_of_an_unhashable_kind_is_a_set_member, test_a_class_whose_metaclass_runs_isinstance_declines_every_relation

**A node built alike is one handle.** Interning shares the nodes of two schemas
built the same way, as Hosoya, Vouillon and Pierce share theirs so that a
reflexivity check is a comparison of handles [HVP05, §5.1], so the trail's
comparisons short-circuit on pointer identity, the order a union sorts its
members by answers two handles of one node at once, and the per-rule caches see
one handle per DAG member. What it buys is that sharing and nothing about a
relation. The table is lossy where theirs keeps every node: a collision evicts
and an entry is weak, so two schemas built alike are one handle while the first
lives and holds its slot. **[LOAD-BEARING: a-node-built-alike-is-one-handle]**

SOURCE: §13.6 "**Hash consing.** Hosoya-Vouillon-Pierce"

IMPLEMENTED-BY: ir/intern.rs, ir/intern.rs::node, ir/intern.rs::members, ir/intern.rs::fields, ir/intern.rs::attributes, ir/intern.rs::clauses, ir.rs::Schema::union_within, ir.rs::<Schema as Ord>::cmp

HELD-BY: a_node_built_twice_is_one_node_in_every_family, sharing_a_child_shares_the_parent_over_it, a_list_built_twice_is_one_list_holding_what_was_built, two_handles_of_one_node_compare_equal_at_once

**Equal validators are one key.** The set a validator denotes, its text, its
digest and what it composes to are questions of a validator, and a table keyed by
`==` asks them of a class of equal ones. A function of the members of a set is one
of their classes exactly where equal members have one image [Alu21, App. A.9, p. 399],
and an equality joining two that answer apart makes the answer whichever was asked
first, as Aluffi's sum of two classes is whichever representatives it is written
with [Alu21, §2.3, p. 28]. A class of the program's own writes its `==` as
it likes, so `==` between two validators asks none: two constants are one where a
pool holds them in one slot, by their exact type and their state where nothing can
change it, and by identity otherwise. Two validators of one set may be unequal, as
the normal form is not canonical, and two equal ones are one set, but where a
predicate answers one value two ways.
**[LOAD-BEARING: equal-validators-denote-one-set]**

IMPLEMENTED-BY: valgebra-py/src/constant.rs::Constant, valgebra-py/src/constant.rs::same_constant, valgebra-py/src/oracle.rs::Told

HELD-BY: a_slot_a_comparison_and_a_digest_name_the_same_constants, test_equality_is_a_congruence, test_two_checks_their_class_calls_equal_are_two_schemas, test_a_bound_in_the_hour_a_zone_repeats_is_the_bound_of_its_fold

### Obligations

**The decision has three answers.** `Relation` on the subtyping side and
`Verdict` on the emptiness side each carry proof, refutation and neither, and
the two-valued surface is a projection of them: a proof is a proof, a refutation
stands on a value, and a decline is reported as itself rather than as either.
**[OBLIGATION: the-decision-has-three-answers]**

SOURCE: §14.1 "The decision's return type destroys the contract's only observable"

HELD-BY: test_the_three_answers_agree_with_the_two, the_relation_folds_are_kleenes_strong_connectives, a_constant_the_walk_stopped_on_proves_and_refutes_nothing, test_a_constant_the_walk_stopped_on_refutes_nothing, test_a_part_that_decides_still_decides_beside_a_stop, the_verdict_folds_are_the_relation_folds_read_as_inhabitation, an_inhabited_difference_over_a_cut_reference_refutes_only_past_the_cut, a_negated_set_the_allowance_cannot_expand_declines, a_union_narrowed_to_one_branch_refutes_where_that_branch_does, test_every_predicate_is_the_proof_answer_of_a_relation

**The budget declines; it never refutes.** Exhausting the work budget answers
neither, on every path a subtyping query can take: through a product, through
the disjointness reading, and through the shared cell an equivalence query
carries across its two directions. The one answer it leaves standing is a
placement the two terms make on their own -- one term, or one a member of the
other -- which costs no step and holds whatever is left. Reaching the depth bound, which holds the
recursion inside the stack, answers neither the same way, in the goals and in
emptiness. **[OBLIGATION: the-budget-declines]**

HELD-BY: the_budget_declines_on_every_subtyping_path, an_exhausted_budget_refuses_to_spend, a_budgeted_equivalence_query_decides_the_same_or_declines, the_budget_declines_on_every_drawn_pair, the_depth_bound_declines_and_gives_its_levels_back

**The goals a query repeats are counted.** The decision to hold no goal in a query's
first steps
rests on a number: zero repeats over the workload shapes, the relation matrix and
the thirty-two field DAG. The number is held by a test-side counter compiled for the core's own
tests, and a memo that changed it would fail the rows. **[OBLIGATION: repeated-goals-are-counted]**

SOURCE: §14.2 "Regularity is held and unspent"

HELD-BY: no_pair_of_the_matrix_repeats_a_goal, a_record_of_thirty_two_fields_sharing_one_schema_repeats_no_goal, the_counter_sees_the_goals_a_query_asks

**Regularity bounds the goals a query asks.** A schema is a finite tree with
back edges into a finite table of definitions, so the subterms reachable by
unfolding it are finitely many, which is the regularity a type is asked
[Cas23, Def. 2.1]. A rule asks a pair of them or a pair built out
of them -- a meet of subterms and their complements from the product rule, the
complement of such a meet where a split's half is asked below a complement, a
union of some of a union's members at any depth from the union rule, the
complement of some of a meet's members where the rest settle it, the one
sequence a meet of sequences is read as, each item the meet of the items its
members hold at that position, a container at one of the lengths it is cut into, up to
a constant, a bound from a fold, and the reading the sets
take of a term naming a definition, one unfolding deep with each reference past
it cut to the top, which the rules are asked of before the build --
so every goal is drawn from a finite closure, which stands where the normal
forms over the atoms a type mentions stand [FCB08, §6.9] and is finite by the
argument of [LN26, §5.1], which pushes a meet below a product and counts what
that builds -- a narrowing builds a record atom no subterm is, and the
sequence reading a sequence none is, finitely many of each -- and the distinct
goals a query reaches are at most its square. With the trail cutting a pair that comes back,
that is the termination argument the saturating algorithm makes, and the work
budget bounds cost rather than standing in for it. The closure is held on the
workload shapes, on the recursive pairs the trail is for, on the rules that
build, and on drawn queries; the pairs of the subterms the two sides hold
together, a tighter count, are held on the same shapes as a measurement. Both
sides, since the query is the one term the subject less the supertype is, read
over the atoms both sides hold [FCB08, §6.9], and the rules read it so: a set
declined against a complement is asked below the subject's complement, a pair
of two subterms of one side. Emptiness is held to the same finiteness: a
recursive meet of maps is read under its cycle rather than unfolded again.
**[OBLIGATION: regularity-bounds-the-goals]**

SOURCE: §14.2 "Regularity bounds the number of distinct"

IMPLEMENTED-BY: decision/emptiness.rs::meet_through_a_reference, valgebra-py/src/build.rs::refuse_a_growing_argument, decision.rs::Schema::split_on_a_set_it_negates, decision.rs::one_container_below

HELD-BY: every_goal_a_query_asks_is_drawn_from_the_closure_of_its_subterms, a_set_a_branch_leaves_out_is_met_with_the_subject_inside_the_closure, a_member_counted_by_a_whole_kind_is_asked_inside_the_closure, a_key_counted_by_a_whole_kind_is_asked_inside_the_closure, a_product_joined_beside_another_member_is_asked_inside_the_closure, what_is_left_of_a_joined_product_is_asked_inside_the_closure, a_field_asked_below_its_split_is_asked_inside_the_closure, a_pair_whose_complements_cancel_is_asked_inside_the_closure, a_pair_asked_with_its_complements_pushed_in_is_asked_inside_the_closure, a_supertype_union_is_respelled_through_its_nested_union_inside_the_closure, a_split_asks_its_halves_past_the_rules_inside_the_closure, a_half_asked_below_a_complement_asks_inside_the_closure, a_mapping_a_rule_rebuilds_is_asked_inside_the_closure, a_container_at_one_length_is_in_the_closure, a_meet_of_sequences_is_asked_as_one_sequence_inside_the_closure, a_meet_of_containers_is_asked_as_one_inside_the_closure, a_meet_of_refinements_is_asked_as_one_inside_the_closure, a_meets_complements_are_moved_across_inside_the_closure, the_goals_a_query_asks_are_pairs_of_the_subterms, the_counter_sees_the_goals_a_query_asks, the_goals_a_drawn_query_asks_are_pairs_of_the_subterms, the_widened_unfolding_is_in_the_closure, a_recursive_meet_of_maps_is_decided_within_its_unfoldings

**A pair is split on one set its supertype negates.** `U ⊆ T` holds exactly
where `U ∧ C ⊆ T` and `U ∧ ¬C ⊆ T` both hold, `C` any set: a decision tree's
node over `C` denotes `(C ∧ B+) ∨ (¬C ∧ B−)` [LN26, §3.1, Def. 3.3], so `U` is
the union of its two halves, and a union is below a set exactly where each
member is [FCB08, Def. 4.1]. The relation makes the split on one `C` its
supertype holds under a complement, where every decider declined, and `is_empty`
reads a meet's complement through the same split, so a pair below an excluded
middle `(¬C ∧ D) ∪ C` -- what JSON Schema means by `anyOf [not C, C]` -- is
proved by both routes alike. `C` must denote a set: a predicate answering two
calls apart obeys no excluded middle.
**[LOAD-BEARING: a-pair-is-split-on-one-set]**

IMPLEMENTED-BY: decision.rs::Schema::split_on_a_set_it_negates

HELD-BY: a_declined_pair_is_split_on_a_set_its_supertype_negates, a_meet_below_an_excluded_middle_is_read_empty_by_its_split, a_split_asks_its_halves_past_the_rules_inside_the_closure

**A cache under coinduction is revertible or absent.** A memo added to the
coinductive procedure must be persistent, so a failed disjunct can roll it
back, or hold only results that rested on no open hypothesis; a memo that is
neither turns a backtracked assumption into a cached falsehood.

What holds it is a **placement** test, and what that test holds is a sentence
rather than a property: a map keyed by a goal pair inside the procedure fails
until the condition is written beside it, and nothing mechanical reads whether
the sentence is true -- so the guard's job
is to make writing the sentence a deliberate act a reviewer sees rather than
an omission nobody does. The tables there are hold results alone, and the tests
below plant a hypothesis under each. **[OBLIGATION: a-memo-is-revertible-or-absent]**

SOURCE: §14.3 "A cache under coinduction must be revertible"

HELD-BY: test_a_memo_without_a_revert_condition_fails_placement, test_the_detector_finds_a_memo_and_reads_the_sentence, a_goal_is_held_for_its_asking, a_goal_answered_by_hypothesis_is_held_for_the_goal_that_opened_it, an_emptiness_read_under_its_own_definition_is_held_for_the_definition_alone, a_goal_read_back_is_a_goal_asked, a_narrowed_meet_is_held_where_it_rests_on_nothing, a_meet_read_under_an_open_one_is_held_where_it_met_none_again, a_pairs_meet_is_held_where_it_rests_on_nothing, a_meet_read_back_spends_what_a_reading_of_it_spends_now, a_meet_read_back_is_a_reading_of_it, the_askings_of_a_question_share_their_readings, a_pair_left_open_under_an_allowance_is_held_for_its_query, a_narrowed_meet_is_asked_once_a_query_an_allowance, a_narrowed_meet_read_back_is_a_reading_of_it, a_cap_is_not_steps_spent, the_meets_open_are_counted, a_long_meet_narrowed_is_read_back_by_its_query

**An exhaustible procedure is searched, not enumerated.** Where the decision is
structural rather than the emptiness reduction, a missing arm is a silent
conservative answer, so the conservative set is *searched* against the second
decider over a drawn universe and the recorded holes are held to a ledger.
**[OBLIGATION: an-exhaustible-procedure-is-searched]**

SOURCE: §13.1 "enumeration is the source of the exponent"; §14.4 "An exhaustible procedure needs the reduction"

HELD-BY: test_the_two_deciders_are_measured_against_each_other, test_decision_decides_true_relations, the_two_deciders_agree_under_an_oracle

**A record's openness is its default field.** An open and a closed record type
differ by the type the keys they do not name take, every value or none
[Cas23, §4], so each is a term a caller writes: `{"a": int}` beside the clause
`anything: anything`, or beside none, a record nested in another saying its own.
No method writes that clause for a caller. One reaching every record a term
declares would read the term, and two terms of one set would open into two sets.
**[OBLIGATION: openness-is-the-default-field]**

SOURCE: §14.6 "the type of its default field"

IMPLEMENTED-BY: ir.rs::clauses_for

HELD-BY: a_records_openness_is_its_clause_over_every_key, test_a_nested_record_says_its_own_openness, test_no_method_opens_or_closes_the_records_of_a_schema

**The IR is exactly as expressive as its producers.** Every variant the enum
has is one the frontend or the fuzzer builds, and a variant no producer reaches
is a surface the decision must be sound over for nothing.
**[OBLIGATION: the-ir-matches-its-producers]**

SOURCE: §14.7 "The IR should be exactly as expressive as its producers"

HELD-BY: every_variant_is_built_by_a_producer_and_the_placeholder_by_none, test_every_variant_is_a_generator_a_representative_or_a_marker, test_no_column_names_a_variant_that_is_gone, test_the_node_table_covers_every_ir_variant

**The kernels hold no value model.** The sets of integers and of floats, the two
automata's walks, the union of summands, the build's budget and the `T⊥` of a key
read nothing of what their letters are, so a universe the kernels cannot hold
fails at the component that reads it and not in them.
**[OBLIGATION: the-kernels-hold-no-value-model]**

HELD-BY: test_no_kernel_names_a_fact_of_the_value_model, test_every_module_free_of_the_value_model_is_a_kernel

**The definition imports nothing from the optimization.** The partition and the
answer types sit below both deciders; no descriptor module names the structural
procedure, and the procedure still imports the lowering it asks when its rules
decline, so the one permitted edge is seen to be used. **[OBLIGATION: the-definition-imports-nothing]**

SOURCE: §14.8 "The definition should not import"

HELD-BY: test_the_definition_imports_nothing_from_the_optimization, test_the_term_imports_nothing_from_the_optimization, test_the_optimization_may_still_depend_on_the_definition

**A frontend over a quotient builds saturated sets.** A value model whose equality
is coarser than Python's reads a quotient of Python's values: JSON holds `1` and
`1.0` as one number, so an `int` that is no `bool` and a `float` it compares equal
to are one class. A set is saturated when it holds a whole class or none of it, and
saturated sets are closed under union, meet and complement, so they are a Boolean
algebra, the one of the sets of classes. `s ≤ t` over Python's values is then
`s ≤ t` over the quotient's, and an answer here is that model's answer. The algebra
cannot enforce it: `Literal[1]` is a set like any other, holding `1` and not `1.0`,
and a relation over it speaks of Python's values. So the frontend owes it, on every
leaf it writes, and the connectives keep it from there.
**[OBLIGATION: a-quotient-universe-builds-saturated-sets]**

HELD-BY: test_a_number_written_two_ways_is_admitted_alike, test_a_leaf_of_one_spelling_tells_the_spellings_apart

### Where this tree departs from its sources

Each is a decision, and none makes a `True` from a relation less than a proof
over the values [the soundness page](../explanation/soundness.md) trusts. A value
outside that trust can be in a set proved empty, and that page names the kinds of
them and pins each by a known-unsound test. They are collected because a departure
nobody writes down is one the next reader rediscovers as a bug.

**The decision is structural, not the emptiness reduction applied uniformly.**
The cost is a hole wherever an arm is missing, and the boundary is
[the decidability page](../explanation/decidability.md); what a missing arm costs is a
decline the descriptor answers, so every relation the completeness ledger
records as decided by neither is one past a build or decision bound, each a
strict row, and the two deciders are measured against each other over a
corpus. The rules distribute a union a meet holds where it holds a
reference, a meet is already being unfolded, or the meet's normal form spans
four clauses at most, no branch of its unions a meet or a union
(`meet_through_a_reference`), where every source decides on the normal form,
which distributes every one: a meet of more unions the rules decline is
answered by the descriptor within its depth, and declines past it.
**[DEVIATION: structural-rather-than-reduction]**

SOURCE: §13.1 "`is_subtype_of` is not that reduction applied uniformly"; §13.1 "That blow-up is why a DNF-based decision needs"

HELD-BY: test_decision_decides_true_relations, test_the_two_deciders_are_measured_against_each_other, the_structural_inclusion_rules_decide_without_the_descriptor

**The core's `is_empty` and the relation below `nothing` are two procedures.** The
source asks one question: `t ≤ s` is `t ∧ ¬s = ∅` [FCB08, §4.1], so a set's
emptiness is its relation below the empty set. `Validator.is_empty` is that
relation, so a caller is answered by one procedure. Inside the core the relation
is the structural procedure and `Schema::is_empty_with` a chain of readings
beside it, asked of a pair's difference where every other reading declined
(`below_by_its_difference`), so a reading one asks and the other does not gives one
set two answers. The kinds
a meet may hold were one: a meet holds no kind a member cannot hold, and a
complement none its inner set holds whole [FCB08, Def. 4.1], which the
relation read below any set and the chain did not. Answering the chain as the
relation too moves no answer of the laws, and moves what three tests of a meet's
complements count, for a question only a pair nothing else decides asks. So there
parity is kept a reading at a time, a reading the relation asks of a meet
asked by the chain of the same meet, and a law over drawn meets holds it. The
relation's set reading of a whole meet is one: the chain asks it of a meet it
would otherwise read a complement at a time, under the nodes a complement both
procedures lower that meet under, and a value it finds ends the question as it
ends the relation's. The union on the right of that relation is another: the complement
of a union is the meet of its members' complements [FCB08, Lem. 6.2], so the chain asks
the other members below the union of the sets a meet's complements leave out before it asks
a complement alone (`below_the_sets_left_out`), and joins the products among those sets as
the relation joins the branches of its union (`with_its_complements_joined`). And the
relation below `nothing` asks a meet still open as the relation of what it holds below what
it leaves out, `t ∧ ¬s = ∅` read from right to left [FCB08, §4.1]
(`asked_as_the_relation_it_is`), so a caller's question about a difference has the readings
the pair has. Parity of answers is a law's; parity of
cost is the instruction gate's, which holds `--decision-emptiness` to twice
`--decision-below` over one corpus.
**[DEVIATION: emptiness-and-the-relation-below-nothing-are-two-procedures]**

SOURCE: §14.4 "completeness is a property of **one**"; §13.1 "`is_subtype_of` is not that reduction applied uniformly"

IMPLEMENTED-BY: decision/emptiness.rs::intersection_verdict, decision/emptiness.rs::Schema::with_its_complements_joined, decision/emptiness.rs::below_the_sets_left_out, decision/emptiness.rs::Schema::the_sets_find_a_value, decision.rs::Schema::inside_what_it_complements, decision.rs::Schema::asked_as_the_relation_it_is

HELD-BY: test_a_container_less_the_branches_one_range_is_cut_into_is_empty, test_a_container_less_one_of_its_kind_is_empty_where_it_lies_inside, the_products_a_meet_leaves_out_are_joined, what_lies_below_two_sets_lies_less_one_below_the_other, a_meet_less_two_lists_is_read_by_its_leaves, an_object_less_two_keywords_over_the_json_values_is_read_by_its_leaves, test_the_objects_less_two_keywords_over_the_json_values_are_related, test_a_set_is_empty_exactly_where_it_is_below_nothing, a_set_is_below_another_where_their_difference_is_read_empty, a_meet_is_read_empty_exactly_where_it_is_below_nothing, below_nothing_exactly_where_read_empty, a_meet_holding_two_complements_is_its_rest_below_either, a_meet_that_may_hold_no_kind_is_read_empty, test_a_meet_that_may_hold_no_kind_is_below_every_set, a_meet_the_sets_find_a_value_in_is_not_read_a_complement_at_a_time, a_meet_of_two_complements_is_read_a_complement_at_a_time, a_meet_below_an_excluded_middle_is_read_empty_by_its_split, a_union_holding_a_scalar_atom_reads_its_other_members_for_their_regions_alone, a_meet_past_the_node_budget_is_read_empty_by_one_relation, a_meet_past_the_node_budget_is_lowered_under_it_a_complement, a_meet_read_empty_stays_empty_beside_one_more_complement, test_a_pair_and_its_difference_are_one_question

**The domain is a family of models, one per interpreter.** Models are
compared by the subtyping they induce, and the source decides the one a
universal model induces [FCB08, §5.3]. Here the values are a family: a list
of `sys.maxsize // 8 + 1` items exists on no `CPython`, while a shorter one
past `REACHED` exists for some kinds on some interpreters and not others. A
proof holds in every supported interpreter's domain, and a refutation stands
on a value every one of them builds, so a refutation or an emptiness turning
on a length in `(REACHED, LONGEST]` is declined: the relation decided is the
one the whole family induces, not one model's.
**[DEVIATION: the-domain-is-one-model-per-interpreter]**

SOURCE: §13.0 "`t1 <= t2` iff `[[t1]] subset-of"

IMPLEMENTED-BY: decision/readings.rs::Schema::length_refused

HELD-BY: a_refutation_stands_on_a_length_every_interpreter_builds, a_witness_length_stops_where_every_interpreter_builds

**The term is built in a normal form short of negation normal form, and it is
not canonical.** Construction applies associativity, commutativity,
idempotence and the identity laws, not absorption, and pushes no complement
inward; no pass reduces a term further. So `==` is the form and not the
set, and two spellings of one set can build to two terms -- `A | (A & B)` and
`A` -- which is why the laws are asserted over the values and the deciders'
agreement over a corpus that adds shapes.
**[DEVIATION: the-normal-form-is-not-canonical]**

SOURCE: §13.1 "construction builds the lattice normal form and no pass reduces it further"; §3 "A rewriter missing rules is sound and incomplete"

HELD-BY: test_eq_is_the_normal_form_and_not_the_set, laws.rs::construction_preserves_membership_over_values

**The IR's keyed map carries no negative component and is not canonicalized.**
The descriptor has one -- `MapAtom::wanted` -- so a negated record has a
representation there; what remains is the IR node, whose `dom` is the field list
as written rather than the semantic domain the paper's operators read. And each
wanted constraint names the labels it excludes where it is made, which is not
the paper's shape: [Cas23, Thm. 4.2] fixes one label set for a whole normal form
before its atoms combine, where an atom here carries its own labels and a meet
unions them. **[DEVIATION: no-negative-clause-component]**

SOURCE: §13.3 "**the `S` component is absent**"

IMPLEMENTED-BY: descr/maps.rs::Wanted

HELD-BY: two_spellings_of_one_keyed_map_are_one_term, a_label_carrying_its_regions_default_is_absorbed

**A `str` part may be split by regular languages.** The partition of a quasi
`K`-step function is any finite one [Cas23, Def. 4.6], and the source fixes it in
advance because two maps with overlapping domains meet in one whose domains
overlap [Cas23, §4.4]. Languages stay a partition at that meet, since each has a
complement and two an intersection, which is how a checker of JSON Schema keeps
`patternProperties` disjoint [HSHP20, §4.1]. That checker's algebra is not closed
under negation, `patternProperties` being one of the operators that stop it
[BBC+26, §5.1]; a split closes it here, the complement of an atom saying of one cell
that a key of it maps outside the cell's field. So an atom carries its own split of
the `str` keys, a meet reads two splits at their common refinement, and a clause
list reads the join of its values on each cell, overlap being a disjunction here.
The property the emptiness rests on asks a key type to be infinite
[Cas23, Lem. 4.7], so a cell with more keys than the atom names and constrains has
one left for each constraint, and the keys of a smaller cell are pinned as a finite
part's are. A name is placed alone: it is run through each pattern of a clause's key, whose
unions, meets and complements are the sets they are [FCB08, Def. 4.1].
**[DEVIATION: the-str-keys-split-by-languages]**

IMPLEMENTED-BY: descr/maps.rs, descr/maps.rs::Narrowed, descr/maps.rs::Narrowed::meet, descr/maps.rs::MapAtom::over_a_split, descr/lower.rs::narrowed_cover, decision/records.rs::holds_the_name_as_a_word, decision/constraints.rs::holds_a_word, decision/records.rs::reads_a_word_by_its_text

HELD-BY: the_laws_hold_over_a_split_of_the_str_keys, emptiness_over_a_split_is_the_dicts_it_holds, a_cell_of_few_keys_is_pinned_and_a_wide_one_is_not, test_a_relation_over_narrowed_keys_answers_as_the_walk_does, test_a_record_is_proved_below_a_split_by_languages_only_where_the_walk_agrees, a_word_is_held_by_the_atoms_of_its_key_as_by_its_set

**Clauses may overlap where the source forbids it.** A key belongs when
*some* clause admits it and its value, in the walk and in subtyping alike, and
two clauses may claim one key: a disjunction, where [Cas23, §4.4] forbids two
domains of one map to overlap and an overlap read at face value is a
conjunction. Neither reads the clauses in order. A part of the keys two clauses read
whole maps to the join of their values, in the split of a record and in the one record a
meet of them is.
**[DEVIATION: clauses-may-overlap]**

IMPLEMENTED-BY: decision/records.rs::parts_of, descr/maps.rs::MapLattice::narrowed_record, ir.rs::canonical_clauses, valgebra-py/src/check/walk/record.rs::covered

HELD-BY: a_part_two_clauses_read_maps_to_the_join_of_their_values, a_name_three_clauses_hold_takes_a_value_of_each_in_the_one_record, test_heterogeneous_mapping_by_key_schema, test_two_clauses_claiming_one_key_are_a_disjunction, test_a_key_belongs_when_some_clause_admits_it_over_drawn_clauses, a_literal_keyed_clause_is_read_beside_the_clauses_that_cover_its_key, a_field_is_read_instead_of_a_clause_that_names_its_key, test_a_parsed_object_is_covered_by_whichever_clause_can_read_its_keys, test_named_field_takes_precedence_over_the_catch_all

**Clauses are quasi-K-step rather than quasi-constant.** A default per
key-type region rather than one default for the rest; nothing against the
literature, which introduces exactly this generalization. **[DEVIATION: clauses-are-quasi-k-step]**

HELD-BY: every_key_falls_in_exactly_one_part, a_map_constrains_one_part_of_the_key_partition

**The trail holds terms, not addresses.** Assumption pairs are compared by
structural equality in a linear scan, short-circuiting on pointer identity for
interned subtrees; the longest trail any recursive shape in hand builds is
two pairs, counted by a recorder at the one push site, `Cx::assuming`, which
both unfoldings of a reference go through, over the shapes the
goal counter carries -- two definitions naming each other through a list and
its complement reach two. A decision leaves the trail as it was
given. **[DEVIATION: the-trail-holds-terms]**

HELD-BY: a_decision_leaves_the_trail_it_was_given, an_assumption_is_read_as_the_pair_it_is, the_longest_trail_any_recursive_shape_builds_is_two_pairs

**The assumption set is popped, not threaded.** A relation proved under an assumption
is discarded with it, so a goal resting on one and reached twice by different paths is
decided twice,
and a decision leaves behind no assumption it did not make. The departure is
from [HVP05, §4.2], whose assumption set serves as a cache of every subtype
relation verified; [AC93, §4.4] passes its trail down and never returns it,
the assumption of [AC93, §1.5] held for the path that makes it, which is what
this does. The cost is the one
an algorithm that keeps nothing across its calls pays, described here rather
than cited -- the analysis is Gapeyev, Levin & Pierce's (JFP 2002), which the
shelf does not hold: a family whose every level reaches the next twice doubles
its work per level. A goal resting on no assumption is held once its query has spent a
few hundred steps, and the family costs a few steps a level past them; one whose every goal
rests on the pair around it doubles to the work budget, which declines it
eighteen levels deep. **[DEVIATION: the-assumption-set-is-popped]**

IMPLEMENTED-BY: decision.rs::Cx::assuming

HELD-BY: a_decision_leaves_an_assumption_it_did_not_make, a_decision_leaves_the_trail_it_was_given, a_query_gives_its_stacks_back_as_it_was_given_them, a_goal_reached_by_two_paths_is_derived_twice_until_it_is_held, subtyping_terminates_on_a_distributed_tower

**The decision is fuel, and what it decides is monotone in neither its steps
nor its rules.** A query spends one step budget, and a pair asked again in its
other spellings an allowance inside it, each a bound no theorem derives.
Fuel "can be quite effective in practice, it lacks semantic completeness
guarantees" [JV20, §10.5], so which pairs are decided depends on the path a
query takes. A sound rule added beside the others can lose an answer that sat
within a few steps of an allowance, and a query that spends every step reads
the two lattice bounds again under steps of their own, so it can decide a pair
a query with steps left declines. What the procedure guarantees is narrower:
a query no bound stopped, which ended with steps left, took no path that turns
on its steps, so with more steps it answers alike and spends alike; and no
two budgets answer one pair two ways, each answer standing on a proof. So a
root question that ends undecided at a bound, with steps of its own left, is
asked once more under a larger allowance, the fast-fail pattern of
[BBC+26, §6] with the same procedure in both tiers: the first asking's answer
stands wherever it decides, and an answer at the first allowance's edge is
lost only where the second declines it too. A meet's complements are read one
at a time as the tentative tests of [BBC+26, §6.2, Alg. 3] are, before any
complete reading, and the tests before the one that answers "must fail
rapidly", so they share the asking's respelling allowance a complement. A
reading of the bindings' that spends no step, a pair read by values, is asked
where the rules decline and before the readings past them, the incomplete check
of the same pattern before the dearer ones [BBC+26, §6]. Every reading is
sound, so the order moves the steps a pair spends and no answer.
**[DEVIATION: the-decision-is-fuel]**

SOURCE: §14.2 "running a work budget instead"; §13.1 "work budget rather than on finiteness of `N(A)`"

IMPLEMENTED-BY: decision.rs::Budget, decision.rs::asked_again, decision/emptiness.rs::Schema::below_the_set_it_complements, decision.rs::Schema::subtype_relation_beside

HELD-BY: a_query_no_bound_stopped_answers_alike_with_more_steps, a_respelled_pair_stops_at_its_allowance, a_spent_query_reads_its_bounds_under_steps_of_its_own, a_question_declined_at_a_bound_is_asked_again_with_more, a_bound_met_beside_the_rules_asks_no_question_again, the_complements_of_a_meet_share_a_respelling_allowance_each, a_reading_beside_the_rules_is_asked_only_where_they_decline

**A memo saves time, and is charged as the reading it stands for.** The
shelf's memos serve complete procedures: an assumption set caching every
relation verified [HVP05, §4.2], and a visited set kept "to handle recursion,
and not as a cache" [LN26, §5.1]. Under fuel a memo is seen through the steps
it saves, and a saved step can move an answer, so a meet's verdict held for a
query is read back charged the steps a reading of it spends now, or for no
step where one narrowed meet is asked a hundred times over, or for one where a
question meets a goal it holds again: its state is
definitive, resting on no assumption [LN26, §5.1], or undecided with no bound met, and
what the steps saved decide is that question's alone. The read-back is exact where the reading's path does not turn
on the steps it has left, and two readings do: the lattice bounds read again only
at no step left, and every respelling's allowance, the lesser of what is left and
its cap. There the verdict read back is one the terms have either way, since a
reading answers soundly or declines. **[DEVIATION: a-memo-is-charged-as-read]**

SOURCE: §14.3 "restricted to results that rested on no open hypothesis"; §14.2 "a memo table is both **finite and complete**"

IMPLEMENTED-BY: decision/emptiness.rs::held_verdict, decision/emptiness.rs::OpenMeet::reading, decision/held.rs, decision/held.rs::Schema::goal_held, decision/held.rs::Schema::emptiness_held

HELD-BY: a_nested_goal_is_asked_once_a_query, a_goal_is_held_for_its_asking, a_meet_read_back_is_a_reading_of_it, a_meet_read_back_spends_what_a_reading_of_it_spends_now, a_spent_query_reads_its_bounds_under_steps_of_its_own, a_respelled_pair_stops_at_its_allowance, a_cap_is_not_steps_spent

**A meet is distributed four clauses wide, and narrowed past that.** The
sources decide a meet on its normal form [FCB08, Def. 6.1, Lem. 6.2], the
union of the meets its union members' branches make with the rest, a meet
distributing over a union in every set-theoretic interpretation
[FCB08, Def. 4.1], which distributes every union it holds. The rules
distribute a meet holding no reference only where its normal form spans four
clauses at most, the bound ty's intersection builder caps its own normal form
at, a branch that is a meet of atoms counted as the one clause its members
join, and past that narrow its unions by the complements beside them, each
branch read in the clause it makes with the members beside it where the meet
is related to a supertype, and drop a guard beside a member of its kind.
Related to a supertype, a meet the other readings leave is brought to
almost-DNF a union at a time [BBC+26, §5.2], below the supertype where every
clause is [BBC+26, (anyOf-l)], and read lazily [BBC+26, §6], so one union is
distributed, a clause holding another distributes it in its own turn, and the
further asking's own steps bound the whole. Read for its emptiness in that
asking, which `is_empty` asks of a meet holding a union and the relation of the
complement of one, a meet is distributed past four clauses the same way, a
union's branch that is a meet holding a union spliced into its clause, so the
set, the set below `nothing` and the universe below its complement answer
alike. Where the subject is made of parts an asking reads its goals by
their leaves too, so a meet under a field or an item is refuted as one at the
root is: a meet drops a member another is below and a union a branch that guards
another kind than the subject's [FCB08, Def. 4.1], and a field's meet holds a value
where the one record it is does [Cas23, (11)]. Four is a peer's
tuning and no result. A meet holding a plain value of one scalar kind is read at
it before a union is distributed, for the steps of one refinement. The narrowing
and the capped distribution split one budget between two readings that each
decide answers the other cannot, so a repair that moves the split trades answers
rather than adding them. A binary decision tree
holds the combination as one structure, its paths the clauses [LN26, §3]; it
is not built here, since on the narrowing family the cost is in the meets the
rules build as they descend, each a term of its own.
**[DEVIATION: a-meet-is-distributed-four-clauses-wide]**

SOURCE: §13.1 "**product** of the sub-forms. That blow-up is why a DNF-based decision needs"

IMPLEMENTED-BY: decision/emptiness.rs::normal_form_within, decision/emptiness.rs::one_clause, decision/emptiness.rs::narrowed_by_its_members, decision/emptiness.rs::in_its_clause, decision.rs::a_meet_distributed_below, decision/emptiness.rs::meet_through_a_reference, decision.rs::asked_distributed, decision.rs::Schema::asked_by_its_branches, decision.rs::a_meet_without_what_a_member_implies, decision/emptiness.rs::the_meet_respelled_s_verdict, decision/readings.rs::Schema::a_guard_leaves_out, decision/readings.rs::Schema::a_plain_value_of_one_kind

HELD-BY: a_union_holding_a_reference_is_distributed_into_the_meet, a_union_in_a_meet_is_narrowed_by_the_members_beside_it, test_a_narrowed_meet_left_open_is_distributed_as_written, a_meet_of_atoms_is_one_clause_and_a_meet_of_unions_is_not, test_a_branch_that_is_a_meet_of_records_is_one_clause, test_a_meet_holding_a_union_is_asked_as_its_clauses, test_a_meet_holding_a_union_answers_as_its_distribution_wherever_it_decides, a_branch_of_a_union_is_read_in_its_clause, test_not_if_any_of_and_one_of_are_read_beside_the_object, test_a_meet_read_for_its_emptiness_is_narrowed_as_written, a_meet_holding_a_union_is_asked_as_its_clauses, a_meet_over_a_union_is_proved_by_its_clauses_and_no_set, a_meet_of_unions_is_below_what_each_clause_is_below, a_meet_whose_union_s_branches_hold_a_union_is_read_empty_by_its_clauses, a_pair_that_parts_under_nested_guards_is_refuted, a_subject_of_stated_kinds_is_refuted_below_nested_guards, a_guard_leaves_out_its_own_kind, a_plain_value_costs_no_clause_of_the_distribution

**The descriptor holds no cycle.** A recursive reference is cut after one
unfolding, to the top where it is read positively and to the bottom under a
complement, the finite approximation of a recursive type at the depth of the
cut [AC93, §3.4]. The representation this one follows holds a recursive type
as a node of a finite graph, its emptiness read by the nodes on the path
[LN26, §4.1], [LN26, §5.1]; here recursion is the rules' trail, so on a
recursive schema the fast path decides fixpoints the descriptor refuses. A
node graph would hold the fixpoint whole, at the price of a node table a
query, a set of visited nodes in every component's emptiness, and a memo
kept only where it rested on no node on the path; it is not built.
**[DEVIATION: the-descriptor-holds-no-cycle]**

SOURCE: §13.4 "**The trail.** Amadio & Cardelli §1.5"

IMPLEMENTED-BY: descr/lower.rs::parts_a_cut_reaches

HELD-BY: an_inhabited_difference_over_a_cut_reference_refutes_only_past_the_cut, a_meet_with_a_recursive_schema_is_decided_by_one_unfolding

**A length bound is held two ways: as lengths by the decision, as states by
the descriptor.** A Boolean term of length bounds over one base holds the
values of that base whose length lies in a set of lengths, the connectives
being set operations on the set [FCB08, Def. 4.1], and the decision reads it
so at any length (`decision/lengths.rs`). A term holding a complement counts over a
base that is a set alone: a list a predicate answers apart is in `list[list[P]]` and in
its complement. The descriptor holds the same bound
as a state for each counted element beside a pattern's automaton, and
refuses one past 584 code points, 4,094 bytes or 2,046 list elements, so one
set is held one way by one decider and refused by the other. A component
pairing an automaton with an ultimately periodic set of the lengths it holds
would hold both alike; it is not built.
**[DEVIATION: a-length-is-a-count-beside-the-automaton]**

SOURCE: §14.5 "`RegularSet`: a minimized DFA per word kind"

IMPLEMENTED-BY: decision/lengths.rs, decision/lengths.rs::lengths_of

HELD-BY: a_term_of_length_bounds_is_decided_as_the_lengths_it_holds, a_base_asking_a_callback_is_read_as_lengths_beside_no_complement, a_length_bound_costs_two_units_an_element

**The dict key partition is by kind.** `1` and `True` are one key to a dict and
two labels to the partition, so an atom requiring both under distinct values
holds no dict, and the descriptor reads it that way. **[DEVIATION: the-key-partition-is-by-kind]**

HELD-BY: an_atom_requiring_a_key_and_its_boolean_holds_no_dict, a_want_with_one_viable_witness_requires_that_key, a_labeled_key_witnesses_a_wanted_key

**The kind partition overlaps at `bool`.** The source's kinds are its three
constructors [FCB08, §6.1], and no value has two of them; its basic types may
overlap, two of them having a nonempty intersection [FCB08, §4.2]. The departure
is making the basic types kinds: `bool`, `int`, `float`, `str`, `bytes` and
`None` come out of the basic kind, and the containers beside them are
constructors of their own. `bool` subclasses `int`, so every boolean is an
integer: a meet of the
two is the booleans rather than empty, and `bool` met with `~int` is empty. The
rules read the pair through `Kind::shares_values_with`, the one exception it
names, and the set representation through the region an integer admits, which
holds the booleans (`Kind::admitted_regions`). A rule reading two kinds as two
disjoint sets would prove `bool & int` empty, which `True` refutes. A plain
value, whose type is the builtin itself, is of one kind, so a reading that names
plain values alone takes the kinds for the partition the source's are.
**[DEVIATION: the-kind-partition-overlaps-at-bool]**

IMPLEMENTED-BY: decision/readings.rs::Schema::type_tag_with, kind.rs, kind.rs::Kind::shares_values_with, kind.rs::Kind::admitted_regions, decision/readings.rs::kept_of

HELD-BY: a_boolean_is_the_one_kind_another_kind_holds, test_a_boolean_is_an_integer_and_no_other_kind_is

**A constraint no fresh key meets is read beside the others.** Property
[Cas23, (11)] reads each constraint of a map atom's `S` on its own, against the
default, under the hypothesis [Cas23, §4.4] states before [Cas23, Lem. 4.7],
that every key type is infinite, so each constraint takes a key no label names
and no other constraint wants. Two things break that here. The parts of `bool`
and `None` hold two keys and one, and a constraint the default cannot meet is
left to the keys the labels name. Those constraints are given keys together: a
key holds one value, which every constraint given it asks for, and the keys a
dict then carries must be keys one dict can hold -- so the one-key record
`{"a": int | str}` is below `{str: ~int} | {str: ~str}`. The search is bounded
by `MAX_ASSIGNMENTS` and declines past it.
**[DEVIATION: pinned-wants-are-read-together]**

IMPLEMENTED-BY: descr/maps.rs::Search::assign

HELD-BY: two_constraints_pinned_to_one_key_ask_it_for_both, a_boolean_the_integer_label_occupies_witnesses_nothing, the_one_none_key_cannot_witness_against_its_own_label, the_search_for_keys_past_its_bound_is_unknown, test_one_key_cannot_witness_two_clauses_of_a_union

**A constant is the values equal to it, so `nan` is the empty set.** The model
takes a singleton type for every constant, `[[b_c]] = {c}` [FCB08, §4.2]. A
literal here denotes `{x | type(x) is type(c) and x == c}`, the constant's exact
type refined by Python's equality: a refined base type [JV20, §3.2] whose
predicate is `==`. Where `==` joins no other value to the constant -- an `int`,
a `bool`, a `str`, `bytes`, `None`, a float or complex number with no zero part,
an instance of a type comparing by identity, which covers the spec's `Literal`
types and an `Enum`'s members -- that is the model's singleton. A constant that
does not equal itself, `float("nan")`, denotes the empty set: a `nan` literal
admits nothing, and a union carrying one beside members a supertype holds is
below that supertype. Where `==` joins more, the literal is wider than its
constant: `Literal[0.0]` holds `-0.0`, `Literal[Decimal("1.00")]` holds
`Decimal("1.0")`, and a type whose `__eq__` is its own may hold values that
differ. So the constant speaks for the literal only where nothing tells the two
apart.
Two values equal under an equality the atoms read through -- an exact builtin's,
a builtin subclass's that keeps it, a standard-library value type's, or identity
-- answer every atom alike but two (a value type is the class the interpreter's
own module binds, never one a module of the program's own binds under its
name): a callback, which may answer any function of
the value, and an attribute record, which reads what two equal instances may
hold apart. Under an equality a builtin subclass defines for itself they need
not: a pattern, a length, a bound and a step read the builtin's storage. A kind
and a class read the type alone, which every value of the literal has as its
constant's exact type, so they answer those values as they answer the constant
under any equality. A bound and a step ask the operand's reflected method too,
which may tell apart two values `==` joins, so an operand answers for them where
that method is a builtin's or a value type's. A `datetime` of a zone that changes
its clock is read as neither, constant or operand: `==` joins the two instants of
an hour the clock repeats. A proof that walks the constant through a supertype is the
literal's where the constant is the only value, or where each node the supertype
reaches reads the type alone or, under an equality read through, is neither of
the two and asks no other operand, and a refutation by a constant equal to itself stands always, since the
constant is a value of its
literal. A meet holding a literal is the union of
each constant's literal met with the rest [FCB08, Lem. 6.2], and takes the same
two answers the other way round: a constant every other member admits inhabits
it, and one a member refuses takes its literal out only where it speaks for the
literal, the refusal read through the member's complement, since the walk
refuses a value it stopped at from a set and its complement alike. A finite set
of constants misses values whatever they are: a fresh `object()` is in no
literal of it, so its complement holds a value, and a kind with infinitely many
values no two of which are equal -- every kind but `None` and `bool` -- holds one
each constant equals none of, so the set is no such kind's whole. `None`'s kind
admits no subclass and is the literal of `None`, read as the table of that one
value. 3.15's `sentinel` compares by identity under an `__eq__` of its own.
**[DEVIATION: a-constant-is-the-values-equal-to-it]**

IMPLEMENTED-BY: decision/literals.rs::finite_set_below, decision/literals.rs::the_constant_speaks_for_the_literal, valgebra-py/src/check/walk/scalar.rs::literal_matches, valgebra-py/src/oracle.rs::<PoolRelations as LeafRelations>::literals_disjoint, valgebra-py/src/oracle.rs::<PoolRelations as LeafRelations>::literal_sets_disjoint, valgebra-py/src/oracle.rs::<PoolRelations as LeafRelations>::constant_is_alone, valgebra-py/src/oracle.rs::<PoolRelations as LeafRelations>::equal_values_read_alike, decision/emptiness.rs::value_count_bounds, decision/literals.rs::FiniteMeet, decision/literals.rs::a_meet_read_by_its_constants, decision/literals.rs::misses_a_fresh_object, decision/literals.rs::spills_past_a_table, decision/literals.rs::values_listed, valgebra-py/src/oracle.rs::is_the_sentinel_type, descr/lower.rs::singleton, descr/floats.rs::FloatSet::just, descr/mod.rs::Descr::float, valgebra-py/src/check/walk/scalar.rs::check_literal, decision/literals.rs::operands_answer_alike, valgebra-py/src/oracle.rs::<PoolRelations as LeafRelations>::answers_equal_values_alike

HELD-BY: a_constant_that_does_not_equal_itself_denotes_no_value, a_constant_unequal_to_itself_is_shared_by_no_two_sets, a_literal_nan_is_the_empty_set, test_nan_never_matches_a_nan_literal, a_constant_speaks_for_its_literal_where_nothing_tells_equal_values_apart, a_constant_is_alone_where_equality_joins_nothing_to_it, test_a_float_zero_literal_is_not_proved_below_a_sign_predicate, test_a_decimal_literal_is_not_proved_below_a_predicate_on_its_exponent, test_an_attribute_record_tells_two_equal_constants_apart, test_a_literal_that_is_its_whole_class_is_proved_below_a_predicate, test_a_literal_is_not_always_a_singleton, a_meet_holding_a_table_is_read_by_its_constants, a_meet_holding_a_table_is_decided_as_its_constants_are_walked, test_a_meet_holding_a_literal_is_decided_as_its_values_are_walked, test_a_literal_met_with_a_deep_complement_is_decided_by_its_constant, equal_values_read_alike_where_the_atoms_read_their_equality, test_a_builtin_subclass_with_its_own_equality_is_not_proved_by_its_constant, test_a_subclass_keeping_its_builtins_equality_is_proved, test_a_proof_between_constants_needs_a_transitive_equality, a_finite_set_of_constants_misses_a_value_of_every_boundless_kind, test_a_finite_set_of_constants_misses_a_value_of_every_boundless_kind, none_is_below_a_schema_where_its_value_is, test_none_is_below_a_schema_where_its_value_is, the_interpreters_sentinel_compares_by_identity, test_a_sentinel_compares_by_identity, the_standard_library_is_the_module_the_interpreter_ships, a_constant_speaks_past_an_operand_that_answers_equal_values_alike, an_operand_answers_equal_values_alike_where_no_method_of_its_own_is_asked, a_datetime_of_a_changing_clock_joins_two_instants, test_a_literal_is_not_proved_past_an_operand_that_tells_equal_values_apart, test_a_literal_datetime_is_proved_by_its_constant_where_one_instant_is_its, a_meet_of_tables_is_read_as_each_constant_places_it, a_meet_of_tables_is_compared_with_a_long_one_whole, test_two_long_lists_are_met_as_two_short_ones

**Membership has a third answer.** The membership predicate is two-valued over
the values it is defined on, and a negation is its `not` [Cas24, Def. 3]. A value is
in the complement of every atom of another kind than its own [FCB08, Lem. 6.21], so a
walk that explains a union asks each branch its test first, and where one branch is
left that branch answers for the union. The
walk answers neither for a value past what it can read -- one past the depth
bound, one inside itself, one that moved while read or that a union's second walk
reads another way, one whose predicate raised
-- and a complement reads its inner walk in Kleene's strong logic, where that
third answer stays the third: `complement(t)` refuses such a value with the
stop's code rather than admitting it
([A stop is not a non-member](walk.md#a-stop-is-not-a-non-member)).
**[DEVIATION: membership-has-a-third-answer]**

IMPLEMENTED-BY: valgebra-py/src/check/walk.rs::member, valgebra-py/src/check/walk.rs::check_union, valgebra-py/src/check/walk.rs::settled_union, valgebra-py/src/check/walk.rs::check_complement, valgebra-py/src/check/walk.rs::explain_past_one_test

HELD-BY: test_a_complement_refuses_a_value_its_inner_walk_stopped_on, test_a_complement_refuses_a_document_its_inner_walk_stopped_on, a_complement_refuses_a_value_its_inner_walk_stopped_on, a_value_a_union_refused_is_not_admitted_by_the_walk_that_explains_it, test_a_value_a_union_refused_is_not_admitted_by_its_report

**The integer and float carriers are `i64` and `f64`, and an integer bound
reaches 1024 bits.** Membership is exact -- the walk reads the Python object --
and a relation *declines* where deciding it takes a value the carrier cannot
spell: a constant, a key or a step past `i64`, a bound past 1024 bits. A bound
is held exactly up to there, as wide as the number it is written with
(`descr/wide.rs::WideInt`), so every bound a float writes is held. A rounded
carrier would be wrong in one direction, so it refuses.

What that bounds is narrower than the whole question, and the narrowing is the
same under both operators. An **inclusion** is settled by the operands rather
than by the sets they name: two steps by the oracle's `%`, where the base and
both steps meet in one kind of number, and two order bounds by the oracle's
comparison. So `MultipleOf(5000)` is proved below `MultipleOf(2500)` and
`Ge(2**70 + 1)` below `Ge(2**70)`, at any size, with no interval and no residue
materialized to say so. A **refutation** needs a value the two schemas
disagree on, and where the subject is narrowed by its step and integer bounds
alone the steps name that value too: `MultipleOf(2500)` is outside
`MultipleOf(5000)` at 2500, at any size. What wants the representation is a
refutation the subject's other constraints take part in, and the meet, whose
period is the one the two steps share. The floats hold those too, for a whole
step up to the period bound: a float is a multiple of it by its own residue, read
exactly, so a step over floats takes the residue table the integers take, with an
interval's ends moved in to the floats of the class, since past `2^53` a class
holds only what the spacing leaves it.
**[DEVIATION: the-carriers-are-i64-and-f64]**

HELD-BY: a_step_past_the_period_bound_is_refused, test_every_edge_of_the_integer_carrier_has_a_row, test_the_relation_is_the_one_recorded, test_a_multiple_is_a_remainder_of_zero, test_a_bound_past_the_carrier_is_proved_by_the_order, steps_entail_only_where_the_remainder_reads_them_alike, test_a_bound_within_1024_bits_is_decided_by_a_value_between, the_operations_hold_past_any_width

**A class is described by what the frontend can read of it.** A class laying
down a layout the frontend cannot read is its `isinstance` test and its kind and
nothing else, so every relation about the structure its instances have is a
question no rule can answer. The record half carries no class for the same
reason the halves are split -- each is then a set the rules already know -- and
it is decided against another record, by width and by depth, record
containment [Cas23, Lem. 2.3] read with an unnamed attribute free, as an open
record leaves it [Cas23, §3.2], and against the
lattice bounds. Against every other node it **declines** in both directions: a
subclass of any kind may carry an attribute, so without an oracle that
enumerates a kind's values there is no witness either way, and a refutation
would report a value nobody has. **[DEVIATION: a-class-is-what-can-be-read]**

IMPLEMENTED-BY: decision/records.rs::attr_record_subtype

HELD-BY: an_attribute_record_relates_to_every_other_node, a_class_met_with_its_attributes_has_a_value_when_its_fields_do, a_refutation_about_a_class_and_its_record_stands_on_an_instance_it_permits

Two places agree with their sources and are named so a reader does not take
them for departures: the gradual atom, which is the top spelled rather than a
node beside `Int` ([above](#gradual-typing)); and the necessary-property suite,
which is named for what all six of its properties are and names the two that are
also metamorphic relations.

**The descriptor's lattice laws are checked one kind at a time.** The word
automata, the integer sets, the floats, the sequences, the sets, the dicts, the
value sets and the descriptors as a whole each have a property suite checked
against membership. The `Lines` component -- a union of lines with a negation
flag, which is how a kind holds its structure beside the objects it admits --
takes a `Whole` naming the kind at every operation, so a law over it is asked
within one kind rather than across the eleven. `Int` is the kind it is asked in,
because its structure is an exact set of values and membership there is decided;
a law over a kind whose component is coarse would hold on a set with two
elements. **[DEVIATION: the-lines-are-checked-per-kind]**

HELD-BY: the_lattice_laws_hold_of_the_lines, the_complement_laws_hold_of_the_lines, a_class_the_order_cannot_close_leaves_the_kind_unknown

## The limit

**No result here is implemented whole.** What is implemented is named per entry,
and the shape of every gap is the same: a construction the paper gives over its
own type language, carried out here over the fragment this IR can spell. The
word component is the classical construction, a complement by exchanging the
accepting states of an automaton `regex-automata` determinized once per pattern,
a product and an emptiness test, on the regular languages a `str` refinement
denotes. Hosoya, Vouillon and Pierce describe it [HVP05, §4.1] and set it aside:
an early XDuce used it, and it realized every exponential blow-up the types
held, so their paper decides inclusion top-down instead. Neither that algorithm
nor the tree-automata inclusion it decides is built, and neither is the
tree-logic engine above. The structural procedure is sound and budget-bounded
and exact on a published fragment, not a decision procedure for the whole
relation. And the interning that shares a name with hash consing is a table of
nodes, not a decision procedure. Where a page here says otherwise, the page is
wrong.

**And one component is attributed to no source at all**, which is a
different and larger gap than any of the above: see [One representation with
no paper here](#one-representation-with-no-paper-here).

The departures are tagged rows in [the ledger above](#where-this-tree-departs-from-its-sources),
each with the tests that hold its cost.

Tooling and toolchain facts are [the references page](references.md), not this
page.
